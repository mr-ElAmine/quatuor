//! The GPU forward pass. A cycle runs rows of one or more streams through the trunk and the
//! head in one command buffer and returns the greedy token of each row. Each stream lives
//! in a state slot: its recurrent states, its KV cache, its PLE history and its tokens.
//! The kernels follow the CPU reference (src/reference) operation by operation.

pub mod draft;
pub mod weights;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bytemuck::Pod;

use crate::application::services::infrastructure::gpu::gpu_profile_service::GpuProfileService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::{GpuCommands, GpuSettled};
use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::{MixerWeights, TargetVector};
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{CycleTime, Heads};
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, GpuStep, GpuTiming, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::{IDX_BLOCK, IDX_DIM, IDX_HEADS, IDX_TOP, Row};
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::label_types::Label;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::gpu::KernelNames;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use weights::Weights;

/// The most dispatches a profiled command buffer times: Metal allows 32 KB of samples.
const PROFILED_DISPATCHES: usize = 2048;

pub struct Engine<'a, A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    gpu: RefCell<GpuService<A>>,
    /// The kernels by their Metal names, for the draft, which names its kernels by text until it leaves `src/legacy/`.
    names: KernelNames,
    /// The clock of the profile, which measures the GPU tick with it, and of the target's cycles.
    clock: Arc<dyn ClockServiceInterface>,
    /// The weights service, which the draft's weights go through too.
    weights_service: &'a WeightsService,
    /// The target: its configuration, weight tables, buffers and modes, its streams, and its cycles and commits.
    target: TargetModelService<'a, A>,
}

/// What `Engine::check_indexer` found: values compared, and how many differ (by more than
/// one bf16 step for `_far`).
#[derive(Debug, Default, serde::Serialize)]
pub struct IndexerCheck {
    pub queries: usize,
    pub query_ulps: usize,
    pub query_far: usize,
    pub block_values: usize,
    pub block_ulps: usize,
    pub block_far: usize,
    pub sparse_rows: usize,
    pub scores: usize,
    /// The largest relative difference of a score.
    pub score_error: f32,
    /// Sparse rows whose list differs from the top blocks of their scores.
    pub list_differences: usize,
    pub attention_values: usize,
    /// The largest relative difference of an attention output (absolute below 1e-3).
    pub attention_error: f32,
}

/// A slot's state at the end of a history (`Engine::snapshot`).
pub struct Snapshot {
    /// The history whose end the state is.
    pub tokens: Vec<u32>,
    conv: Vec<f32>,
    /// In half precision, as the engine keeps it.
    ssm: Vec<u16>,
    ple: Vec<f32>,
    /// `[QSA layer][position][kv heads × head]` in half precision, or empty.
    keys: Vec<u16>,
    values: Vec<u16>,
    /// With an indexer: `[QSA layer][position][128]` and `[QSA layer][block][128]`, bf16.
    index_keys: Vec<u16>,
    index_blocks: Vec<u16>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        4 * (self.conv.len() + self.ple.len()) + 2 * (self.ssm.len() + self.keys.len() + self.values.len() + self.index_keys.len() + self.index_blocks.len())
    }
}

/// A tensor name without its layer: `blk.3.attn_q.weight` gives `attn_q`.
fn kind(name: &str) -> &str {
    let name = name.strip_suffix(".weight").unwrap_or(name);
    match name.strip_prefix("blk.").or_else(|| name.strip_prefix("layers.")) {
        Some(rest) => rest.split_once('.').map_or(rest, |(_, kind)| kind),
        None => name,
    }
}

impl<'a, A: GpuInfrastructureInterface> Engine<'a, A> {
    /// Loads the weights and allocates `slots` streams of `context` positions each.
    /// An engine of `slots` streams of `context` positions each. `taps`: layers whose stream
    /// mean `taps` returns; `captures`: layers whose next layer's block input `captures`
    /// returns, for the draft.
    pub fn new(
        mut gpu: GpuService<A>,
        shim: &'a LegacyShim,
        target_file: &'a dyn TargetFileServiceInterface,
        slots: usize,
        context: usize,
        taps: Vec<usize>,
        captures: Vec<usize>,
        mut progress: impl FnMut(&str),
    ) -> Result<Self> {
        let clock = shim.clock();
        let weights_service = shim.weights();
        let names = KernelNames::default();
        let target = TargetLoaderService::new(weights_service).load(&mut gpu, target_file, slots, context, taps, captures, &mut progress).legacy()?;
        Ok(Self { gpu: RefCell::new(gpu), names, clock, weights_service, target })
    }

    /// Starts or stops the profile mode; stopping returns the GPU time per label.
    pub fn profile(&self, on: bool) -> Option<BTreeMap<String, (usize, f64)>> {
        let profile = on.then(|| GpuProfileService::new(Arc::clone(&self.clock), PROFILED_DISPATCHES));
        self.gpu.borrow_mut().profile(profile).map(GpuProfileService::totals)
    }

    pub fn weight_bytes(&self) -> usize {
        self.target.weights.bytes(&self.gpu.borrow())
    }

    /// The tokens of `slot`'s stream so far.
    pub fn history(&self, slot: usize) -> &[u32] {
        &self.target.history[slot]
    }

    /// Empties `slot` for a new stream. No cycle may be in flight.
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        self.target.settled = self.target.settle(self.gpu.get_mut()).legacy()?;
        self.target.history[slot].clear();
        let g = &self.target.config.gdn();
        let conv = self.target.gdn_layers * (g.conv_kernel() - 1) * g.conv_dim();
        self.gpu.borrow().write::<f32>(&mut self.target.state.conv, &self.target.settled)[slot * conv..(slot + 1) * conv].fill(0.0);
        let ssm = self.target.gdn_layers * g.value_heads() * g.head() * g.head();
        self.gpu.borrow().write::<u16>(&mut self.target.state.ssm, &self.target.settled)[slot * ssm..(slot + 1) * ssm].fill(0);
        let ple = (self.target.config.ple().conv_kernel() - 1) * self.target.config.ple().ngram() * self.target.config.streams() * self.target.config.embd();
        self.gpu.borrow().write::<f32>(&mut self.target.state.ple, &self.target.settled)[slot * ple..(slot + 1) * ple].fill(0.0);
        Ok(())
    }

    /// The sizes, in values, of a slot's convolution, GDN and PLE states.
    fn state_sizes(&self) -> (usize, usize, usize) {
        let g = &self.target.config.gdn();
        (
            self.target.gdn_layers * (g.conv_kernel() - 1) * g.conv_dim(),
            self.target.gdn_layers * g.value_heads() * g.head() * g.head(),
            (self.target.config.ple().conv_kernel() - 1) * self.target.config.ple().ngram() * self.target.config.streams() * self.target.config.embd(),
        )
    }

    /// The state at the end of `slot`'s history, and with `kv` the QSA keys and values of its
    /// positions: what `restore` needs to resume the stream there. No cycle may be in flight.
    pub fn snapshot(&mut self, slot: usize, kv: bool) -> Result<Snapshot> {
        let settled = self.target.settle(self.gpu.get_mut()).legacy()?;
        let (conv, ssm, ple) = self.state_sizes();
        let part = |buffer: &A::Buffer, n: usize| self.gpu.borrow().read::<f32>(&buffer, &settled)[slot * n..(slot + 1) * n].to_vec();
        let (mut keys, mut values, mut index_keys, mut index_blocks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if kv {
            let row = self.target.config.attn().kv_heads() * self.target.config.attn().head();
            let positions = self.target.history[slot].len();
            let len = positions * row;
            for layer in 0..self.target.qsa_layers {
                let at = (slot * self.target.qsa_layers + layer) * self.target.context * row;
                keys.extend_from_slice(&self.gpu.borrow().read::<u16>(&self.target.state.keys, &settled)[at..at + len]);
                values.extend_from_slice(&self.gpu.borrow().read::<u16>(&self.target.state.values, &settled)[at..at + len]);
                if self.target.indexer {
                    let at = (slot * self.target.qsa_layers + layer) * self.target.context * IDX_DIM;
                    index_keys.extend_from_slice(&self.gpu.borrow().read::<u16>(&self.target.state.index_keys, &settled)[at..at + positions * IDX_DIM]);
                    let at = at / IDX_BLOCK;
                    index_blocks
                        .extend_from_slice(&self.gpu.borrow().read::<u16>(&self.target.state.index_blocks, &settled)[at..at + positions / IDX_BLOCK * IDX_DIM]);
                }
            }
        }
        Ok(Snapshot {
            tokens: self.target.history[slot].clone(),
            conv: part(&self.target.state.conv, conv),
            ssm: self.gpu.borrow().read::<u16>(&self.target.state.ssm, &settled)[slot * ssm..(slot + 1) * ssm].to_vec(),
            ple: part(&self.target.state.ple, ple),
            keys,
            values,
            index_keys,
            index_blocks,
        })
    }

    /// Resumes in `slot` the stream that `snapshot` closes: its state, its history, and its
    /// KV rows if it holds them. Without them, `slot` must be the slot it was taken from,
    /// whose rows of the history's positions no cycle has written since. No cycle may be in
    /// flight.
    pub fn restore(&mut self, slot: usize, snapshot: &Snapshot) -> Result<()> {
        self.target.settled = self.target.settle(self.gpu.get_mut()).legacy()?;
        let (conv, ssm, ple) = self.state_sizes();
        self.gpu.borrow().write::<f32>(&mut self.target.state.conv, &self.target.settled)[slot * conv..(slot + 1) * conv].copy_from_slice(&snapshot.conv);
        self.gpu.borrow().write::<u16>(&mut self.target.state.ssm, &self.target.settled)[slot * ssm..(slot + 1) * ssm].copy_from_slice(&snapshot.ssm);
        self.gpu.borrow().write::<f32>(&mut self.target.state.ple, &self.target.settled)[slot * ple..(slot + 1) * ple].copy_from_slice(&snapshot.ple);
        if !snapshot.keys.is_empty() {
            let row = self.target.config.attn().kv_heads() * self.target.config.attn().head();
            let positions = snapshot.tokens.len();
            let len = positions * row;
            for layer in 0..self.target.qsa_layers {
                let at = (slot * self.target.qsa_layers + layer) * self.target.context * row;
                let from = layer * len..(layer + 1) * len;
                self.gpu.borrow().write::<u16>(&mut self.target.state.keys, &self.target.settled)[at..at + len].copy_from_slice(&snapshot.keys[from.clone()]);
                self.gpu.borrow().write::<u16>(&mut self.target.state.values, &self.target.settled)[at..at + len].copy_from_slice(&snapshot.values[from]);
                if self.target.indexer {
                    let (len, at) = (positions * IDX_DIM, (slot * self.target.qsa_layers + layer) * self.target.context * IDX_DIM);
                    self.gpu.borrow().write::<u16>(&mut self.target.state.index_keys, &self.target.settled)[at..at + len]
                        .copy_from_slice(&snapshot.index_keys[layer * len..(layer + 1) * len]);
                    let (len, at) = (positions / IDX_BLOCK * IDX_DIM, at / IDX_BLOCK);
                    self.gpu.borrow().write::<u16>(&mut self.target.state.index_blocks, &self.target.settled)[at..at + len]
                        .copy_from_slice(&snapshot.index_blocks[layer * len..(layer + 1) * len]);
                }
            }
        }
        self.target.history[slot].clone_from(&snapshot.tokens);
        Ok(())
    }

    /// Recomputes on the CPU, from the GPU's own inputs, what the indexer kernels wrote for
    /// the last QSA layer of the last cycle: the rows' queries, the slot's block keys up to
    /// `positions`, the rows' scores and their lists of blocks. Each is compared with the
    /// GPU's, as counts of differences. No cycle may be in flight.
    pub fn check_indexer(&self, slot: usize, positions: usize, rows: &[usize]) -> Result<IndexerCheck> {
        ensure!(self.target.indexer, "the indexer runs past {} positions", self.target.config.attn().indexer_top_k());
        let (dim, heads, layer) = (IDX_DIM, IDX_HEADS, self.target.qsa_layers - 1);
        let qsa = |il| match self.target.weights.layer(il).mixer() {
            MixerWeights::Qsa(qsa) => Some(qsa),
            MixerWeights::Gdn(_) => None,
        };
        let indexer = (0..self.target.config.layers()).filter_map(qsa).last().context("a QSA layer")?.indexer();
        let vectors = self.gpu.borrow().read::<f32>(self.target.weights.vectors(), &self.target.settled);
        let vector = |found: Result<TargetVector, AppError>| -> Result<&[f32]> {
            let at = found.legacy()?.offset() / 4;
            Ok(&vectors[at..at + dim])
        };
        let (q_norm, k_norm) = (vector(indexer.q_norm())?, vector(indexer.k_norm())?);
        let rope = self.gpu.borrow().read::<f32>(&self.target.rope, &self.target.settled);
        let bf = |x: f32| half::bf16::from_f32(x).to_bits();
        let widen = |h: u16| half::bf16::from_bits(h).to_f32();
        // RMS norm, scale and rotation of one head at `pos`, as the kernels do it.
        let prepare = |v: &mut [f32], norm: &[f32], pos: usize| {
            let inv = 1.0 / ((v.iter().map(|x| x * x).sum::<f32>() / dim as f32 + self.target.config.eps()).sqrt());
            for (x, w) in v.iter_mut().zip(norm) {
                *x = *x * inv * w;
            }
            for i in 0..32 {
                let (c, s) = (rope[(pos * 32 + i) * 2], rope[(pos * 32 + i) * 2 + 1]);
                let (x0, x1) = (v[i], v[i + 32]);
                v[i] = x0 * c - x1 * s;
                v[i + 32] = x1 * c + x0 * s;
            }
        };
        let near = |a: u16, b: u16| a.abs_diff(b) <= 1;
        let mut check = IndexerCheck::default();
        let qraw = self.gpu.borrow().read::<f32>(&self.target.a.index_qraw, &self.target.settled);
        let gpu_q = self.gpu.borrow().read::<u16>(&self.target.a.index_q, &self.target.settled);
        let infos = self.gpu.borrow().read::<Row>(&self.target.a.rows, &self.target.settled);
        for &t in rows {
            for h in 0..heads {
                let mut v = qraw[(t * heads + h) * dim..(t * heads + h + 1) * dim].to_vec();
                prepare(&mut v, q_norm, infos[t].pos as usize);
                for (d, &x) in v.iter().enumerate() {
                    let gpu = gpu_q[(t * heads + h) * dim + d];
                    check.queries += 1;
                    check.query_ulps += usize::from(gpu != bf(x));
                    check.query_far += usize::from(!near(gpu, bf(x)));
                }
            }
        }
        let keys = &self.gpu.borrow().read::<u16>(&self.target.state.index_keys, &self.target.settled)
            [(slot * self.target.qsa_layers + layer) * self.target.context * dim..];
        let blocks = &self.gpu.borrow().read::<u16>(&self.target.state.index_blocks, &self.target.settled)
            [(slot * self.target.qsa_layers + layer) * self.target.context / IDX_BLOCK * dim..];
        for b in 0..positions / IDX_BLOCK {
            let mut v: Vec<f32> =
                (0..dim).map(|d| (0..IDX_BLOCK).map(|j| widen(keys[(b * IDX_BLOCK + j) * dim + d])).fold(0.0, |s, k| s + k) / IDX_BLOCK as f32).collect();
            prepare(&mut v, k_norm, b * IDX_BLOCK);
            for (d, &x) in v.iter().enumerate() {
                check.block_values += 1;
                check.block_ulps += usize::from(blocks[b * dim + d] != bf(x));
                check.block_far += usize::from(!near(blocks[b * dim + d], bf(x)));
            }
        }
        let scores = self.gpu.borrow().read::<f32>(&self.target.a.index_scores, &self.target.settled);
        let lists = self.gpu.borrow().read::<u32>(&self.target.a.index_lists, &self.target.settled);
        let width = self.target.context / IDX_BLOCK;
        for &t in rows {
            let complete = (infos[t].pos as usize + 1) / IDX_BLOCK;
            if complete <= IDX_TOP {
                continue;
            }
            check.sparse_rows += 1;
            let row_scores = &scores[t * width..t * width + complete];
            for (b, &gpu) in row_scores.iter().enumerate() {
                let score: f32 = (0..heads)
                    .map(|h| (0..dim).map(|d| widen(gpu_q[(t * heads + h) * dim + d]) * widen(blocks[b * dim + d])).sum::<f32>().max(0.0))
                    .sum::<f32>()
                    / (dim as f32).sqrt();
                check.scores += 1;
                check.score_error = check.score_error.max((score - gpu).abs() / score.abs().max(1e-6));
            }
            // The top blocks of the GPU's own scores, ties to the earlier block, in order.
            let mut order: Vec<usize> = (0..complete).collect();
            order.sort_by(|&a, &b| row_scores[b].total_cmp(&row_scores[a]).then(a.cmp(&b)));
            let mut top: Vec<u32> = order[..IDX_TOP].iter().map(|&b| b as u32).collect();
            top.sort_unstable();
            check.list_differences += usize::from(top != lists[t * IDX_TOP..(t + 1) * IDX_TOP]);
        }
        // The gated attention output of every 8th row: over the positions of its list and its
        // tail past IDX_TOP complete blocks, else over every position up to its own.
        let at = &self.target.config.attn();
        let (q_heads, head, kv_width) = (at.heads(), at.head(), at.kv_heads() * at.head());
        let queries = self.gpu.borrow().read::<f32>(&self.target.a.queries, &self.target.settled);
        let qg = self.gpu.borrow().read::<f32>(&self.target.a.qg, &self.target.settled);
        let attn = self.gpu.borrow().read::<f32>(&self.target.a.attn, &self.target.settled);
        let cache = (slot * self.target.qsa_layers + layer) * self.target.context * kv_width;
        let half = |h: &u16| half::f16::from_bits(*h).to_f32();
        let kc: Vec<f32> =
            self.gpu.borrow().read::<u16>(&self.target.state.keys, &self.target.settled)[cache..cache + positions * kv_width].iter().map(half).collect();
        let vc: Vec<f32> =
            self.gpu.borrow().read::<u16>(&self.target.state.values, &self.target.settled)[cache..cache + positions * kv_width].iter().map(half).collect();
        for &t in rows.iter().step_by(8) {
            let pos = infos[t].pos as usize;
            let complete = (pos + 1) / IDX_BLOCK;
            let positions: Vec<usize> = if complete <= IDX_TOP {
                (0..=pos).collect()
            } else {
                let list = &lists[t * IDX_TOP..(t + 1) * IDX_TOP];
                list.iter().flat_map(|&b| b as usize * IDX_BLOCK..(b as usize + 1) * IDX_BLOCK).chain(complete * IDX_BLOCK..=pos).collect()
            };
            for h in 0..q_heads {
                let q = &queries[(t * q_heads + h) * head..(t * q_heads + h + 1) * head];
                let kv = (h / (q_heads / at.kv_heads())) * head;
                let logits: Vec<f32> =
                    positions.iter().map(|&j| q.iter().zip(&kc[j * kv_width + kv..]).map(|(a, b)| a * b).sum::<f32>() / (head as f32).sqrt()).collect();
                let most = logits.iter().copied().fold(f32::MIN, f32::max);
                let weights: Vec<f32> = logits.iter().map(|l| (l - most).exp()).collect();
                let total: f32 = weights.iter().sum();
                for d in 0..head {
                    let value: f32 = positions.iter().zip(&weights).map(|(&j, w)| w * vc[j * kv_width + kv + d]).sum::<f32>() / total;
                    let gate = qg[t * 2 * q_heads * head + h * 2 * head + head + d];
                    let expected = value / (1.0 + (-gate).exp());
                    let gpu = attn[(t * q_heads + h) * head + d];
                    check.attention_values += 1;
                    check.attention_error = check.attention_error.max((expected - gpu).abs() / expected.abs().max(1e-3));
                }
            }
        }
        Ok(check)
    }

    /// The final hidden state of row `t` of the last cycle, before the LM head.
    pub fn hidden(&self, t: usize) -> &[f32] {
        let e = self.target.config.embd();
        &self.gpu.borrow().read::<f32>(&self.target.a.mixed, &self.target.settled)[t * e..(t + 1) * e]
    }

    /// The logits of row `t` of the last cycle.
    pub fn logits(&self, t: usize) -> &[f32] {
        let v = self.target.config.vocab();
        &self.gpu.borrow().read::<f32>(&self.target.a.logits, &self.target.settled)[t * v..(t + 1) * v]
    }

    /// The draft's inputs of the last cycle: `[row][capture][embd]`.
    pub fn captures(&self) -> &A::Buffer {
        &self.target.a.captures
    }

    /// The experts chosen for row `t` of the last cycle at layer `il`.
    pub fn routes(&self, il: usize, t: usize) -> Vec<u32> {
        let used = self.target.config.moe().used();
        let all = self.gpu.borrow().read::<u32>(&self.target.a.route, &self.target.settled);
        let at = (il * MAX_ROWS + t) * used * 2;
        all[at..at + 2 * used].iter().step_by(2).copied().collect()
    }

    /// The taps of row `t` of the last cycle: `[tap][embd]`.
    pub fn taps(&self, t: usize) -> &[f32] {
        let n = self.target.taps.len().max(1) * self.target.config.embd();
        &self.gpu.borrow().read::<f32>(&self.target.a.taps, &self.target.settled)[t * n..(t + 1) * n]
    }

    /// Runs one cycle on `rows` (slot, token): the rows of a slot must be consecutive, and
    /// they continue its stream in order. Returns where the time went and the greedy next
    /// token of each row that gets the head (`heads`), in order; `logits` gives their logits.
    /// A cycle that verifies a draft leaves the recurrent states as they were; `commit` then
    /// keeps the accepted rows of each slot.
    pub fn cycle(&mut self, rows: &[(usize, u32)], verify: bool, heads: Heads) -> Result<(CycleTime, Vec<u32>)> {
        let (time, tokens) = self.target.cycle(self.gpu.get_mut(), &*self.clock, rows, verify, heads).legacy()?;
        Ok((time, tokens.to_vec()))
    }

    /// Asks the system to start reading the table rows of `tokens[positions]`, which a later
    /// cycle of the stream of `tokens` will read (`TargetModelService::prefetch`).
    pub fn prefetch(&mut self, tokens: &[u32], positions: std::ops::Range<usize>) -> Result<()> {
        self.target.prefetch(tokens, positions).legacy()
    }

    /// One dispatch of the draft, which names its kernel by text, named in the profile and the skip filter by it.
    pub(crate) fn dispatch<P: Pod>(&self, cmd: &mut GpuCommands<A>, kernel: &str, binds: &[Bind<'_, A::Buffer>], params: P, launch: Launch) -> Result<()> {
        self.labelled(cmd, "", self.names.kernel(kernel)?, binds, params, launch)
    }

    /// Runs the expert kernels in half precision (inputs and products, sums in float): faster,
    /// with relative errors near 1e-3 on the expert outputs. Off by default: exact.
    pub fn set_half_experts(&mut self, on: bool) {
        self.target.half_experts = on;
    }

    /// Runs the half expert kernels on matrix tiles from `rows` rows per cycle.
    pub fn set_tile_rows(&mut self, rows: usize) {
        self.target.tile_rows = rows;
    }

    pub fn half_experts(&self) -> bool {
        self.target.half_experts
    }

    /// Decodes the weights of the dense matrix-tile kernels in half where a kernel exists
    /// (scales rounded to half: relative errors near 1e-3 on the outputs). Off by default.
    pub fn set_half_dense(&mut self, on: bool) {
        self.target.linear.set_half_dense(on);
    }

    pub fn half_dense(&self) -> bool {
        self.target.linear.half_dense()
    }

    /// Leaves out the dispatches whose label contains one of `labels`: a measure of their
    /// cost, the results being wrong.
    pub fn skip(&mut self, labels: Vec<String>) {
        self.gpu.get_mut().skip((!labels.is_empty()).then(|| GpuSkipService::new(labels)));
    }

    /// One dispatch, named in the profile and the skip filter by `part` and its kernel, or by its kernel alone when
    /// `part` is empty.
    fn labelled<P: Pod>(&self, cmd: &mut GpuCommands<A>, part: &str, kernel: Kernel, binds: &[Bind<'_, A::Buffer>], params: P, launch: Launch) -> Result<()> {
        self.gpu.borrow_mut().dispatch(cmd, GpuStep::new(Label::new(part, kernel), binds, &params, launch)).legacy()
    }

    /// The most threads a threadgroup of the draft's kernel `kernel` may have.
    pub(crate) fn max_threads(&self, kernel: &str) -> Result<usize> {
        let kernel = self.names.kernel(kernel)?;
        Ok(self.gpu.borrow_mut().max_threads(kernel).legacy()? as usize)
    }

    /// A command buffer of the main queue, timed dispatch by dispatch in profile mode.
    pub(crate) fn commands(&self) -> Result<GpuCommands<A>> {
        self.gpu.borrow_mut().commands(GpuQueue::Main).legacy()
    }

    /// Runs `cmd` and waits for it; in profile mode, its dispatches add to the profile.
    pub(crate) fn finish(&self, cmd: GpuCommands<A>) -> Result<(GpuSettled, GpuTiming)> {
        self.gpu.borrow_mut().finish(cmd).legacy()
    }

    /// The proof of the target's last wait, for the host reads and writes between cycles.
    pub(crate) fn settled(&self) -> &GpuSettled {
        &self.target.settled
    }

    /// Records the tokens the stream of `slot` keeps, when the recording is on: only then does `tokens` run.
    pub fn record_accept(&self, slot: usize, tokens: impl FnOnce() -> Vec<u32>) {
        if let Some(recorder) = self.gpu.borrow_mut().recorder() {
            recorder.accept(slot, &tokens());
        }
    }

    pub(crate) fn gpu(&self) -> &RefCell<GpuService<A>> {
        &self.gpu
    }

    pub(crate) fn target_file(&self) -> &'a dyn TargetFileServiceInterface {
        self.target.target_file
    }

    pub(crate) fn weights_service(&self) -> &'a WeightsService {
        self.weights_service
    }

    /// The token embedding row of `token`, in f32.
    pub(crate) fn embedding(&self, token: u32, out: &mut [f32]) -> Result<()> {
        self.target.target_file.embedding_row(token, out).legacy()
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` the matrix `name` of the draft's `weights`, through the linear service.
    pub(crate) fn linear_with<'b>(
        &self,
        cmd: &mut GpuCommands<A>,
        weights: &Weights<A>,
        name: &str,
        x: impl Into<Bind<'b, A::Buffer>>,
        y: impl Into<Bind<'b, A::Buffer>>,
        n: usize,
    ) -> Result<()>
    where
        A::Buffer: 'b,
    {
        let matrix = LinearMatrix::new(weights.matrix(name)?, &weights.codes, &weights.meta, kind(name));
        self.target.linear.encode(&mut self.gpu.borrow_mut(), cmd, matrix, x.into(), y.into(), n, &self.target.a.none).legacy()
    }

    /// Keeps the first `count` rows of each slot `(slot, count)` of the last cycle, which
    /// verified a draft: the recurrent states move past them and the slot's stream ends
    /// after them. A slot of that cycle left out keeps none of its rows.
    pub fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<()> {
        self.target.commit(self.gpu.get_mut(), accepted).legacy()
    }
}
