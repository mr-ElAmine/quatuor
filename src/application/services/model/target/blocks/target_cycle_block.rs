use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target::target_error_code::TARGET_COMMIT_MISSING;
use crate::application::services::model::target::target_error_code::TARGET_CONTEXT_EXCEEDED;
use crate::application::services::model::target::target_error_code::TARGET_ROWS_INVALID;
use crate::application::services::model::target::target_error_code::TARGET_SLOT_INVALID;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::MixerWeights;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_constants::SEND_BEFORE_LAYERS;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::CycleTime;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::kernel::kernel_abi_types::IDX_BLOCK;
use crate::domain::kernel::kernel_abi_types::Row;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// Runs one cycle on `rows` (slot, token): the rows of a slot must be consecutive, and they continue its stream in
    /// order. Returns where the time went, read on `clock`, and the greedy next token of each row that gets the head
    /// (`heads`), in order, from a buffer reserved at load. A cycle that verifies a draft leaves the recurrent states as
    /// they were; `commit` then keeps the accepted rows of each slot.
    pub(crate) fn cycle(
        &mut self,
        gpu: &mut GpuService<A>,
        clock: &dyn ClockServiceInterface,
        rows: &[(usize, u32)],
        verify: bool,
        heads: Heads,
    ) -> Result<(CycleTime, &[u32]), AppError> {
        let begun = clock.now();
        if rows.is_empty() || rows.len() > MAX_ROWS {
            return Err(AppError::new(TARGET_ROWS_INVALID, format!("a cycle runs 1 to {MAX_ROWS} rows")));
        }
        if rows.len() > VERIFY_ROWS && (verify || heads != Heads::Last) {
            return Err(AppError::new(TARGET_ROWS_INVALID, format!("a cycle that verifies or gets the head on every row runs at most {VERIFY_ROWS} rows")));
        }
        if self.uncommitted {
            return Err(AppError::new(TARGET_COMMIT_MISSING, "the last cycle verified a draft: commit it first"));
        }
        if let Some(recorder) = gpu.recorder() {
            recorder.cycle(rows, &self.history, heads, verify);
        }
        self.settled = self.settle(gpu)?;
        self.scratch.lengths.clear();
        self.scratch.lengths.extend((0..self.slots).map(|slot| self.history[slot].len()));
        self.scratch.groups.clear();
        self.scratch.infos.clear();
        for (t, &(slot, token)) in rows.iter().enumerate() {
            if slot >= self.slots {
                return Err(AppError::new(TARGET_SLOT_INVALID, format!("no slot {slot}")));
            }
            match self.scratch.groups.last_mut() {
                Some(g) if g.slot == slot as u32 => g.count += 1,
                _ => {
                    if self.scratch.groups.iter().any(|g| g.slot == slot as u32) {
                        return Err(AppError::new(TARGET_ROWS_INVALID, "the rows of a stream must be consecutive"));
                    }
                    self.scratch.groups.push(Group { slot: slot as u32, first: t as u32, count: 1, unused: 0 });
                }
            }
            let pos = self.history[slot].len();
            if pos >= self.context {
                return Err(AppError::new(TARGET_CONTEXT_EXCEEDED, format!("slot {slot} is full ({} positions)", self.context)));
            }
            self.history[slot].push(token);
            self.scratch.infos.push(Row { slot: slot as u32, pos: pos as u32 });
        }
        self.inputs(gpu, rows)?;
        if verify {
            self.verified.clear();
            self.verified.extend(self.scratch.groups.iter().map(|g| (*g, self.scratch.lengths[g.slot as usize])));
            self.uncommitted = true;
        }
        let inputs = clock.seconds_since(begun);

        let n = rows.len();
        let verify = u32::from(verify);
        // The most complete blocks of a row: past IDX_TOP, the row attends sparsely.
        let blocks = self.scratch.infos.iter().map(|r| (r.pos as usize + 1) / IDX_BLOCK).max().unwrap_or(0);
        let mut cmd = gpu.commands(GpuQueue::Main)?;
        for il in 0..self.config.layers() {
            if SEND_BEFORE_LAYERS.contains(&il) {
                // The GPU starts on the first layers while the next ones are encoded.
                gpu.send(&mut cmd)?;
            }
            let layer = self.weights.layer(il);
            if let Some(ple) = layer.ple() {
                self.ple(gpu, &mut cmd, ple, n, self.scratch.groups.len(), verify)?;
            }
            self.hc_mix(gpu, &mut cmd, layer.hc_attn(), n)?;
            if let Some(k) = self.captures.iter().position(|&id| id + 1 == il) {
                let step = Step { width: self.captures.len() as u32, layer: k as u32, ..Step::default() };
                Self::labelled(
                    gpu,
                    &mut cmd,
                    Kernel::Model(ModelKernel::Capture),
                    &[(&self.a.mixed).into(), (&self.a.captures).into()],
                    step,
                    Launch::new([self.config.embd() / 256, n, 1], [256, 1, 1], 0),
                )?;
            }
            match layer.mixer() {
                MixerWeights::Gdn(gdn) => self.gdn(gpu, &mut cmd, il, gdn, n, self.scratch.groups.len(), verify)?,
                MixerWeights::Qsa(qsa) => self.qsa(gpu, &mut cmd, il, qsa, n, blocks)?,
            }
            self.combine(gpu, &mut cmd, layer.hc_attn(), false, n)?;
            self.hc_mix(gpu, &mut cmd, layer.hc_ffn(), n)?;
            self.ffn(gpu, &mut cmd, il, layer.ffn(), n)?;
            self.combine(gpu, &mut cmd, layer.hc_ffn(), true, n)?;
            if let Some(k) = self.taps.iter().position(|&l| l == il) {
                let step = Step { width: self.taps.len() as u32, layer: k as u32, ..Step::default() };
                Self::labelled(
                    gpu,
                    &mut cmd,
                    Kernel::Model(ModelKernel::HcTap),
                    &[(&self.a.res).into(), (&self.a.taps).into()],
                    step,
                    Launch::new([self.config.embd() / 256, n, 1], [256, 1, 1], 0),
                )?;
            }
        }
        self.hc_mix(gpu, &mut cmd, self.weights.head().hc(), n)?;
        let headed = match heads {
            Heads::Every => {
                self.linear(gpu, &mut cmd, self.weights.head().output(), &self.a.mixed, &self.a.logits, n)?;
                n
            }
            Heads::Last => {
                self.scratch.last.clear();
                self.scratch.last.extend(self.scratch.groups.iter().map(|g| g.first + g.count - 1));
                let last = &self.scratch.last;
                gpu.write::<u32>(&mut self.a.head_rows, &self.settled)[..last.len()].copy_from_slice(last);
                let binds = [(&self.a.mixed).into(), (&self.a.head_in).into(), (&self.a.head_rows).into()];
                let launch = Launch::new([self.config.embd() / 256, last.len(), 1], [256, 1, 1], 0);
                Self::labelled(gpu, &mut cmd, Kernel::Model(ModelKernel::GatherRows), &binds, Step::default(), launch)?;
                self.linear(gpu, &mut cmd, self.weights.head().output(), &self.a.head_in, &self.a.logits, last.len())?;
                last.len()
            }
        };
        let step = Step { width: self.config.vocab() as u32, ..Step::default() };
        Self::labelled(
            gpu,
            &mut cmd,
            Kernel::Model(ModelKernel::Argmax),
            &[(&self.a.logits).into(), (&self.a.tokens).into()],
            step,
            Launch::linear(headed, 1024),
        )?;
        let encode = clock.seconds_since(begun) - inputs;
        let (settled, timing) = gpu.finish(cmd)?;
        self.settled = settled;
        if gpu.recorder().is_some() {
            let tokens = gpu.read::<u32>(&self.a.tokens, &self.settled);
            if let Some(recorder) = gpu.recorder() {
                recorder.cycle_end(&tokens[..headed]);
            }
        }
        let wait = clock.seconds_since(begun) - inputs - encode;
        let time = CycleTime::new(inputs, encode, wait, timing.seconds());
        self.scratch.tokens.clear();
        self.scratch.tokens.extend_from_slice(&gpu.read::<u32>(&self.a.tokens, &self.settled)[..headed]);
        Ok((time, &self.scratch.tokens))
    }
}
