//! The DFlash2 draft on the GPU (kernels/draft.metal). It reads, for each token of a
//! stream, the block inputs the target keeps for it (`Engine::captures`): `ingest` turns
//! them into its KV cache. `propose` then runs a block of 8 rows, an anchor token and 7
//! mask tokens, through its 5 layers and the target's vocabulary head, and a selector
//! walks one path through the 16 best candidates of each position.

use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::draft::draft_loader_service::DraftLoaderService;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::application::services::model::draft::draft_weights_types::DraftMatrix;
use crate::domain::decoding::decoding_constants::{MAX_ROWS, VERIFY_ROWS};
use crate::domain::gpu::gpu_types::{Bind, GpuStep, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::{D_BLOCK, DraftRow, DraftStep, Step};
use crate::domain::kernel::kernel_types::{DraftKernel, Kernel, ModelKernel};
use crate::domain::kernel::label_types::Label;
use crate::legacy::engine::Engine;
use crate::legacy::legacy_shim::LegacyResult;
use anyhow::{Result, ensure};
use bytemuck::Pod;
/// The tokens a draft proposes after an anchor, and its probability of each (its own
/// softmax, before the selector's transitions).
#[derive(Clone, Copy, Debug, Default)]
pub struct Proposal {
    pub tokens: [u32; D_BLOCK - 1],
    pub probabilities: [f32; D_BLOCK - 1],
}

/// The threshold of `Proposal::budget` for a verify cycle of `streams` streams. Below 8, the
/// cycle reads its weights for few rows and one more row costs little; from 8, each row costs
/// its share of the computation. On the bench, against one threshold for all: at 1 stream 0.6
/// makes 9 % more tokens per second than 0.7; at 16 streams 0.7 makes 1.3 % (pages of the PLE
/// table in memory) to 2.8 % (read from the disk) more than 0.6, 0.8 and 0.9 no more; at 4 and
/// 8 streams 0.6 and 0.7 are equal.
pub fn default_threshold(streams: usize) -> f32 {
    if streams < 8 { 0.6 } else { 0.7 }
}

impl Proposal {
    /// How many leading tokens to verify: while the product of their probabilities stays
    /// at least `threshold` (all of them for a threshold of 0).
    pub fn budget(&self, threshold: f32) -> usize {
        let mut product = 1.0;
        self.probabilities
            .iter()
            .take_while(|&&p| {
                product *= p;
                product >= threshold
            })
            .count()
    }
}

/// The draft's side of a slot's state (`Draft::snapshot`).
pub struct DraftSnapshot {
    filled: usize,
    /// `[layer][position][kv heads × head]`, or empty.
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct Draft<'a, A: GpuInfrastructureInterface> {
    model: DraftModelService<'a, A>,
}
impl<'a, A: GpuInfrastructureInterface> Draft<'a, A> {
    pub fn open(file: &'a dyn DraftFileServiceInterface, engine: &Engine<'_, A>, slots: usize, context: usize, vocab: usize) -> Result<Self> {
        let model = DraftLoaderService::new(engine.weights_service(), engine.target_file())
            .load(&engine.gpu().borrow(), engine.settled(), file, slots, context, vocab)
            .legacy()?;
        Ok(Self { model })
    }

    fn dispatch<P: Pod>(
        engine: &Engine<'_, A>,
        cmd: &mut GpuCommands<A>,
        kernel: Kernel,
        binds: &[Bind<'_, A::Buffer>],
        params: P,
        launch: Launch,
    ) -> Result<()> {
        engine.gpu().borrow_mut().dispatch(cmd, GpuStep::new(Label::kernel(kernel), binds, &params, launch)).legacy()
    }
    fn linear<'b>(
        &self,
        engine: &Engine<'_, A>,
        cmd: &mut GpuCommands<A>,
        matrix: DraftMatrix,
        x: impl Into<Bind<'b, A::Buffer>>,
        y: impl Into<Bind<'b, A::Buffer>>,
        n: usize,
    ) -> Result<()>
    where
        A::Buffer: 'b,
    {
        engine.target.linear_draft(&mut engine.gpu().borrow_mut(), cmd, self.model.weights.matrix(matrix), x.into(), y.into(), n).legacy()
    }
    pub fn weight_bytes(&self, engine: &Engine<'_, A>) -> usize {
        self.model.weights.bytes(&engine.gpu().borrow())
    }

    /// Forgets the stream of `slot`.
    pub fn reset(&mut self, slot: usize) {
        self.model.filled[slot] = 0;
    }

    /// The positions of `slot`'s stream, and with `kv` their keys and values: what `restore`
    /// needs to resume the stream there (`Engine::snapshot`).
    pub fn snapshot(&self, engine: &Engine<'_, A>, slot: usize, kv: bool) -> DraftSnapshot {
        let filled = self.model.filled[slot];
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        if kv {
            let row = self.model.config.kv_heads() * self.model.config.head();
            for layer in 0..self.model.config.layers() {
                let at = (slot * self.model.config.layers() + layer) * self.model.context * row;
                keys.extend_from_slice(&engine.gpu().borrow().read::<f32>(&self.model.keys, engine.settled())[at..at + filled * row]);
                values.extend_from_slice(&engine.gpu().borrow().read::<f32>(&self.model.values, engine.settled())[at..at + filled * row]);
            }
        }
        DraftSnapshot { filled, keys, values }
    }

    /// Resumes in `slot` the stream that `snapshot` closes (`Engine::restore`).
    pub fn restore(&mut self, engine: &Engine<'_, A>, slot: usize, snapshot: &DraftSnapshot) {
        if !snapshot.keys.is_empty() {
            let row = self.model.config.kv_heads() * self.model.config.head();
            let len = snapshot.filled * row;
            for layer in 0..self.model.config.layers() {
                let at = (slot * self.model.config.layers() + layer) * self.model.context * row;
                let from = layer * len..(layer + 1) * len;
                engine.gpu().borrow().write::<f32>(&mut self.model.keys, engine.settled())[at..at + len].copy_from_slice(&snapshot.keys[from.clone()]);
                engine.gpu().borrow().write::<f32>(&mut self.model.values, engine.settled())[at..at + len].copy_from_slice(&snapshot.values[from]);
            }
        }
        self.model.filled[slot] = snapshot.filled;
    }

    fn step(&self) -> DraftStep {
        DraftStep {
            layers: self.model.config.layers() as u32,
            context: self.model.context as u32,
            window: self.model.config.window() as u32,
            eps: self.model.config.eps(),
            scale: 1.0 / (self.model.config.head() as f32).sqrt(),
            ..DraftStep::default()
        }
    }

    /// Adds to the KV cache of each `(slot, first, count)` the rows `first .. first + count`
    /// of the target's last cycle: the next `count` tokens of the slot's stream.
    pub fn ingest(&mut self, engine: &Engine<'_, A>, entries: &[(usize, usize, usize)]) -> Result<()> {
        let total: usize = entries.iter().map(|e| e.2).sum();
        ensure!(total <= MAX_ROWS, "a draft ingests up to {MAX_ROWS} rows at once");
        if total == 0 {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(total);
        for &(slot, _, count) in entries {
            ensure!(self.model.filled[slot] + count <= self.model.context, "the draft's cache of slot {slot} is full");
            rows.extend((0..count).map(|i| DraftRow { slot: slot as u32, pos: (self.model.filled[slot] + i) as u32, first: 0, unused: 0 }));
            self.model.filled[slot] += count;
        }
        engine.gpu().borrow().write::<DraftRow>(&mut self.model.ctx_rows, engine.settled())[..total].copy_from_slice(&rows);
        let (e, width) = (self.model.config.embd(), self.model.config.targets().len() * self.model.config.embd());
        let mut cmd = engine.commands()?;
        let mut at = 0;
        for &(_, first, count) in entries {
            self.linear(
                engine,
                &mut cmd,
                self.model.weights.fc,
                Bind::new(engine.captures(), first * width * 4),
                Bind::new(&self.model.ctx, at * e * 4),
                count,
            )?;
            at += count;
        }
        let step = self.step();
        Self::dispatch(
            engine,
            &mut cmd,
            Kernel::Draft(DraftKernel::DraftNorm),
            &[(&self.model.ctx).into(), self.model.weights.vector(self.model.weights.hidden_norm), (&self.model.ctx_n).into()],
            step,
            Launch::linear(total, 256),
        )?;
        for l in 0..self.model.config.layers() {
            let layer = &self.model.weights.layers[l];
            self.linear(engine, &mut cmd, layer.k, &self.model.ctx_n, &self.model.kx, total)?;
            self.linear(engine, &mut cmd, layer.v, &self.model.ctx_n, &self.model.vx, total)?;
            let binds = [
                (&self.model.kx).into(),
                (&self.model.vx).into(),
                self.model.weights.vector(layer.k_norm),
                (&self.model.rope).into(),
                (&self.model.ctx_rows).into(),
                (&self.model.keys).into(),
                (&self.model.values).into(),
            ];
            let step = DraftStep { layer: l as u32, ..step };
            Self::dispatch(
                engine,
                &mut cmd,
                Kernel::Draft(DraftKernel::KvStore),
                &binds,
                step,
                Launch::new([total, self.model.config.kv_heads(), 1], [32, 1, 1], 0),
            )?;
        }
        engine.finish(cmd)?;
        Ok(())
    }

    /// Proposes the 7 tokens after the `anchor` of each `(slot, anchor)`: the anchor is the
    /// token after the last one ingested for the slot. Each proposal comes with the draft's
    /// probability of each of its tokens.
    pub fn propose(&mut self, engine: &Engine<'_, A>, requests: &[(usize, u32)]) -> Result<Vec<Proposal>> {
        let n = requests.len() * D_BLOCK;
        ensure!(n <= VERIFY_ROWS, "a draft runs up to {} blocks at once", VERIFY_ROWS / D_BLOCK);
        let e = self.model.config.embd();
        {
            let h = engine.gpu().borrow().write::<f32>(&mut self.model.h, engine.settled());
            let rows = engine.gpu().borrow().write::<DraftRow>(&mut self.model.rows, engine.settled());
            for (b, &(slot, anchor)) in requests.iter().enumerate() {
                ensure!(self.model.filled[slot] + D_BLOCK <= self.model.context, "the draft's cache of slot {slot} is full");
                engine.embedding(anchor, &mut h[b * D_BLOCK * e..(b * D_BLOCK + 1) * e])?;
                for r in 0..D_BLOCK {
                    if r > 0 {
                        h[(b * D_BLOCK + r) * e..(b * D_BLOCK + r + 1) * e].copy_from_slice(&self.model.mask_row);
                    }
                    rows[b * D_BLOCK + r] = DraftRow { slot: slot as u32, pos: (self.model.filled[slot] + r) as u32, first: (b * D_BLOCK) as u32, unused: 0 };
                }
            }
        }
        {
            let table = self.model.predecessor_codebook;
            let width = self.model.config.rank() * 2;
            let anchors = engine.gpu().borrow().write::<u8>(&mut self.model.anchor_rows, engine.settled());
            for (b, &(_, anchor)) in requests.iter().enumerate() {
                anchors[b * width..(b + 1) * width].copy_from_slice(&table[anchor as usize * width..(anchor as usize + 1) * width]);
            }
        }
        let mut cmd = engine.commands()?;
        for l in 0..self.model.config.layers() {
            self.layer(engine, &mut cmd, l, n)?;
        }
        let step = self.step();
        Self::dispatch(
            engine,
            &mut cmd,
            Kernel::Draft(DraftKernel::DraftNorm),
            &[(&self.model.h).into(), self.model.weights.vector(self.model.weights.norm), (&self.model.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        self.linear(engine, &mut cmd, self.model.weights.head, &self.model.hn, &self.model.logits, n)?;
        let threads = ((engine.gpu().borrow_mut().max_threads(Kernel::Draft(DraftKernel::TopK)).legacy()? as usize).min(1024) / 32) * 32;
        let step = DraftStep { stride: self.model.head_ids.len() as u32, ..step };
        let binds = [(&self.model.logits).into(), (&self.model.top_index).into(), (&self.model.top_value).into(), (&self.model.log_sum).into()];
        Self::dispatch(engine, &mut cmd, Kernel::Draft(DraftKernel::TopK), &binds, step, Launch::linear(n, threads))?;
        self.linear(engine, &mut cmd, self.model.weights.selector, &self.model.hn, &self.model.select, n)?;
        let binds = [
            (&self.model.top_index).into(),
            (&self.model.top_value).into(),
            (&self.model.select).into(),
            (&self.model.log_sum).into(),
            (&self.model.predecessor).into(),
            (&self.model.successor).into(),
            (&self.model.anchor_rows).into(),
            (&self.model.chosen).into(),
            (&self.model.chosen_probability).into(),
        ];
        let step = DraftStep { stride: self.model.config.rank() as u32, ..step };
        Self::dispatch(engine, &mut cmd, Kernel::Draft(DraftKernel::DraftSelect), &binds, step, Launch::linear(requests.len(), 32))?;
        let (settled, _) = engine.finish(cmd)?;
        let chosen = engine.gpu().borrow().read::<u32>(&self.model.chosen, &settled);
        let probability = engine.gpu().borrow().read::<f32>(&self.model.chosen_probability, &settled);
        Ok((0..requests.len())
            .map(|b| {
                let mut path = Proposal::default();
                for k in 0..D_BLOCK - 1 {
                    path.tokens[k] = self.model.head_ids[chosen[b * (D_BLOCK - 1) + k] as usize];
                    path.probabilities[k] = probability[b * (D_BLOCK - 1) + k];
                }
                path
            })
            .collect())
    }

    /// One draft layer on the `n` block rows of `h`.
    fn layer(&self, engine: &Engine<'_, A>, cmd: &mut GpuCommands<A>, l: usize, n: usize) -> Result<()> {
        let c = &self.model.config;
        let layer = &self.model.weights.layers[l];
        let step = DraftStep { layer: l as u32, ..self.step() };

        let conv = Launch::new([c.embd() / 256, n, 1], [256, 1, 1], 0);
        // Attention, between the two sides of its convolution.
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DraftNorm),
            &[(&self.model.h).into(), self.model.weights.vector(layer.input_norm), (&self.model.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        self.linear(engine, cmd, layer.attention, &self.model.hn, &self.model.dynamic, n)?;
        let base = self.model.weights.vector(layer.attention_base);
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DynConv),
            &[(&self.model.hn).into(), (&self.model.dynamic).into(), base, (&self.model.xa).into()],
            step,
            conv,
        )?;

        self.linear(engine, cmd, layer.q, &self.model.xa, &self.model.q, n)?;
        self.linear(engine, cmd, layer.k, &self.model.xa, &self.model.kb, n)?;
        self.linear(engine, cmd, layer.v, &self.model.xa, &self.model.vb, n)?;
        let mut heads = |x: &A::Buffer, norm: usize, heads: usize, stride: usize| -> Result<()> {
            let step = DraftStep { heads: heads as u32, stride: stride as u32, ..step };
            let binds = [x.into(), self.model.weights.vector(norm), (&self.model.rope).into(), (&self.model.rows).into()];
            Self::dispatch(engine, cmd, Kernel::Draft(DraftKernel::HeadNormRope), &binds, step, Launch::new([n, heads, 1], [32, 1, 1], 0))
        };
        heads(&self.model.q, layer.q_norm, c.heads(), c.heads() * c.head())?;
        heads(&self.model.kb, layer.k_norm, c.kv_heads(), c.kv_heads() * c.head())?;
        let binds = [
            (&self.model.q).into(),
            (&self.model.kb).into(),
            (&self.model.vb).into(),
            (&self.model.keys).into(),
            (&self.model.values).into(),
            (&self.model.rows).into(),
            (&self.model.att).into(),
        ];
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DraftAttend),
            &binds,
            step,
            Launch::new([n, c.kv_heads(), 1], [32 * c.heads() / c.kv_heads(), 1, 1], 0),
        )?;
        self.linear(engine, cmd, layer.o, &self.model.att, &self.model.ao, n)?;
        let finish = DraftStep { side: 1, accumulate: 1, ..step };
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DynConv),
            &[(&self.model.ao).into(), (&self.model.dynamic).into(), base, (&self.model.h).into()],
            finish,
            conv,
        )?;
        // The MLP, between the two sides of its convolution.
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DraftNorm),
            &[(&self.model.h).into(), self.model.weights.vector(layer.post_norm), (&self.model.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        self.linear(engine, cmd, layer.mlp, &self.model.hn, &self.model.dynamic, n)?;
        let base = self.model.weights.vector(layer.mlp_base);
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DynConv),
            &[(&self.model.hn).into(), (&self.model.dynamic).into(), base, (&self.model.xa).into()],
            step,
            conv,
        )?;
        self.linear(engine, cmd, layer.gate, &self.model.xa, &self.model.gate, n)?;
        self.linear(engine, cmd, layer.up, &self.model.xa, &self.model.up, n)?;
        let total = n * c.ffn();
        let silu = Step { width: total as u32, ..Step::default() };
        Self::dispatch(
            engine,
            cmd,
            Kernel::Model(ModelKernel::SiluMul),
            &[(&self.model.gate).into(), (&self.model.up).into()],
            silu,
            Launch::linear(total.div_ceil(256), 256),
        )?;
        self.linear(engine, cmd, layer.down, &self.model.gate, &self.model.ao, n)?;
        Self::dispatch(
            engine,
            cmd,
            Kernel::Draft(DraftKernel::DynConv),
            &[(&self.model.ao).into(), (&self.model.dynamic).into(), base, (&self.model.h).into()],
            finish,
            conv,
        )
    }
}
