use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::draft::draft_error_code::DRAFT_ROWS_INVALID;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::gpu::gpu_types::{GpuQueue, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::{D_BLOCK, DraftRow, DraftStep};
use crate::domain::kernel::kernel_types::{DraftKernel, Kernel};

impl<A: GpuInfrastructureInterface> DraftModelService<'_, A> {
    /// Proposes the 7 tokens after the `anchor` of each `(slot, anchor)`: the anchor is the
    /// token after the last one ingested for the slot. Each proposal comes with the draft's
    /// probability of each of its tokens.
    pub fn propose(&mut self, gpu: &mut GpuService<A>, target: &TargetModelService<'_, A>, requests: &[(usize, u32)]) -> Result<&[Proposal], AppError> {
        let n = requests.len() * D_BLOCK;
        if n > VERIFY_ROWS {
            return Err(AppError::new(DRAFT_ROWS_INVALID, format!("a draft runs up to {} blocks at once", VERIFY_ROWS / D_BLOCK)));
        }
        let e = self.config.embd();
        {
            let h = gpu.write::<f32>(&mut self.h, target.settled(gpu).proof());
            let rows = gpu.write::<DraftRow>(&mut self.rows, target.settled(gpu).proof());
            for (b, &(slot, anchor)) in requests.iter().enumerate() {
                Self::check_space(self.filled[slot], D_BLOCK, self.context, slot)?;
                target.embedding(anchor, &mut h[b * D_BLOCK * e..(b * D_BLOCK + 1) * e])?;
                for r in 0..D_BLOCK {
                    if r > 0 {
                        h[(b * D_BLOCK + r) * e..(b * D_BLOCK + r + 1) * e].copy_from_slice(&self.mask_row);
                    }
                    rows[b * D_BLOCK + r] = DraftRow { slot: slot as u32, pos: (self.filled[slot] + r) as u32, first: (b * D_BLOCK) as u32, unused: 0 };
                }
            }
        }
        {
            let table = self.predecessor_codebook;
            let width = self.config.rank() * 2;
            let anchors = gpu.write::<u8>(&mut self.anchor_rows, target.settled(gpu).proof());
            for (b, &(_, anchor)) in requests.iter().enumerate() {
                anchors[b * width..(b + 1) * width].copy_from_slice(&table[anchor as usize * width..(anchor as usize + 1) * width]);
            }
        }
        let mut cmd = gpu.commands(GpuQueue::Main)?;
        for l in 0..self.config.layers() {
            self.layer(gpu, target, &mut cmd, l, n)?;
        }
        let step = self.step();
        Self::dispatch(
            gpu,
            &mut cmd,
            DraftKernel::DraftNorm,
            &[(&self.h).into(), self.weights.vector(self.weights.norm), (&self.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        self.linear(gpu, target, &mut cmd, self.weights.head, &self.hn, &self.logits, n)?;
        let threads = ((gpu.max_threads(Kernel::Draft(DraftKernel::TopK))? as usize).min(1024) / 32) * 32;
        let step = DraftStep { stride: self.head_ids.len() as u32, ..step };
        let binds = [(&self.logits).into(), (&self.top_index).into(), (&self.top_value).into(), (&self.log_sum).into()];
        Self::dispatch(gpu, &mut cmd, DraftKernel::TopK, &binds, step, Launch::linear(n, threads))?;
        self.linear(gpu, target, &mut cmd, self.weights.selector, &self.hn, &self.select, n)?;
        let binds = [
            (&self.top_index).into(),
            (&self.top_value).into(),
            (&self.select).into(),
            (&self.log_sum).into(),
            (&self.predecessor).into(),
            (&self.successor).into(),
            (&self.anchor_rows).into(),
            (&self.chosen).into(),
            (&self.chosen_probability).into(),
        ];
        let step = DraftStep { stride: self.config.rank() as u32, ..step };
        Self::dispatch(gpu, &mut cmd, DraftKernel::DraftSelect, &binds, step, Launch::linear(requests.len(), 32))?;
        let (settled, _) = gpu.finish(cmd)?;
        let chosen = gpu.read::<u32>(&self.chosen, &settled);
        let probability = gpu.read::<f32>(&self.chosen_probability, &settled);

        let proposals = &mut self.scratch.proposals;
        proposals.clear();
        for b in 0..requests.len() {
            let at = b * (D_BLOCK - 1);
            proposals.push(Proposal::new(&self.head_ids, &chosen[at..], &probability[at..]));
        }
        Ok(proposals)
    }
}
