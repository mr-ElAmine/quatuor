//! The GPU forward pass. A cycle runs rows of one or more streams through the trunk and the
//! head in one command buffer and returns the greedy token of each row. Each stream lives
//! in a state slot: its recurrent states, its KV cache, its PLE history and its tokens.
//! The kernels follow the CPU reference (src/reference) operation by operation.

pub mod draft;
pub mod weights;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use bytemuck::Pod;

use crate::application::services::infrastructure::gpu::gpu_profile_service::GpuProfileService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::{GpuCommands, GpuPending, GpuSettled};
use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::target::target_error_code::TARGET_KERNEL_MISSING;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::{
    FfnWeights, GdnWeights, HcWeights, MixerWeights, PleWeights, QsaWeights, TargetMatrix, TargetVector,
};
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::{GDN_THREADS, GROUPED_ROWS, MAX_ROWS, VERIFY_ROWS};
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, GpuStep, GpuTiming, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::{ATT_CHUNKS, ColumnParams, GROUP_SLICE, Group, IDX_BLOCK, IDX_DIM, IDX_HEADS, IDX_TOP, Row, Step, TILE_PAIRS};
use crate::domain::kernel::kernel_format_types::{ColumnRows, ExpertBatch, ExpertPart};
use crate::domain::kernel::kernel_types::{ColumnKernel, Kernel, ModelKernel};
use crate::domain::kernel::label_types::Label;
use crate::domain::trace::trace_types::{TraceCycle, TraceHeads, TraceSlot};
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::gpu::KernelNames;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use weights::Weights;

/// The rows of a cycle that get the head (output norm, LM head, argmax).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Heads {
    /// Every row: at most `VERIFY_ROWS` rows.
    Every,
    /// The last row of each stream: a prompt read needs only the token after it.
    Last,
}

/// The most dispatches a profiled command buffer times: Metal allows 32 KB of samples.
const PROFILED_DISPATCHES: usize = 2048;

/// The positions a row attends split into at most `ATT_CHUNKS` chunks, in whole steps of 32.
const ATT_STEP: usize = 32;
/// The SIMD groups `qsa_attend` aims at, one per chunk of a row and a key head: a cycle of
/// many rows splits their positions in fewer chunks (measured best at 1024 rows: 2 chunks).
const ATT_SIMD_GROUPS: usize = 4096;

/// Rows from which the grouped expert kernels take the pairs of one expert 8 at a time, not 4
/// (the `_b8` variants): enough pairs per expert to pay for their extra registers and
/// threadgroup memory. Measured expert time of the 8 variant against the 4 one: +7 % at 32
/// rows, +1 % at 64, -1.6 % at 96, -3.7 % at 131, -5 % at 256.
const WIDE_ROWS: usize = 96;

/// From this many slots, a commit goes to the GPU's side queue, which runs it alongside the
/// draft. Against the main queue, with the GDN states in half: +4.4 % tokens per second at
/// 8 streams and +2.7 % at 16, the same at 4; at 1, the wait on the other queue costs up to
/// 1.5 ms per cycle.
const SIDE_COMMIT_SLOTS: usize = 8;

/// Where the time of a cycle went, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CycleTime {
    /// Embeddings, PLE rows and row descriptions written by the CPU.
    pub inputs: f64,
    /// Encoding the command buffer.
    pub encode: f64,
    /// From the commit to the end of the wait.
    pub wait: f64,
    /// The GPU's own start-to-end time.
    pub gpu: f64,
}

pub struct Engine<'a, A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    gpu: RefCell<GpuService<A>>,
    /// The kernels by their Metal names, for the draft, which names its kernels by text until it leaves `src/legacy/`.
    names: KernelNames,
    /// The proof of the last wait: the host reads and writes the buffers under it between cycles.
    settled: GpuSettled,
    /// The clock of the profile, which measures the GPU tick with it.
    clock: Arc<dyn ClockServiceInterface>,
    /// The weights service, which the draft's weights go through too.
    weights_service: &'a WeightsService,
    /// The PLE table rows of each row of a cycle, `config.ple().heads()` per row, reserved at load.
    ple_rows: Vec<usize>,
    /// The tokens of each slot's stream so far.
    history: Vec<Vec<u32>>,
    /// The groups of the last cycle, when it verified a draft, and the length of each
    /// slot's history before it.
    verified: Option<Vec<(Group, usize)>>,
    /// The last `commit`, which the GPU may still run alongside the draft: `settle` waits
    /// for it before the CPU touches the state or the cycle buffers again.
    committing: RefCell<Option<GpuPending<A>>>,
    /// The target's data that the blocks read: its configuration, weight tables, buffers and modes.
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
        let settled = gpu.settle(None).legacy()?;
        Ok(Self {
            gpu: RefCell::new(gpu),
            names,
            settled,
            clock,
            weights_service,
            ple_rows: Vec::with_capacity(MAX_ROWS * target.config.ple().heads()),
            history: vec![Vec::new(); slots],
            verified: None,
            committing: RefCell::new(None),
            target,
        })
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
        &self.history[slot]
    }

    /// Empties `slot` for a new stream. No cycle may be in flight.
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        self.settled = self.settle()?;
        self.history[slot].clear();
        let g = &self.target.config.gdn();
        let conv = self.target.gdn_layers * (g.conv_kernel() - 1) * g.conv_dim();
        self.gpu.borrow().write::<f32>(&mut self.target.state.conv, &self.settled)[slot * conv..(slot + 1) * conv].fill(0.0);
        let ssm = self.target.gdn_layers * g.value_heads() * g.head() * g.head();
        self.gpu.borrow().write::<u16>(&mut self.target.state.ssm, &self.settled)[slot * ssm..(slot + 1) * ssm].fill(0);
        let ple = (self.target.config.ple().conv_kernel() - 1) * self.target.config.ple().ngram() * self.target.config.streams() * self.target.config.embd();
        self.gpu.borrow().write::<f32>(&mut self.target.state.ple, &self.settled)[slot * ple..(slot + 1) * ple].fill(0.0);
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
    pub fn snapshot(&self, slot: usize, kv: bool) -> Result<Snapshot> {
        let settled = self.settle()?;
        let (conv, ssm, ple) = self.state_sizes();
        let part = |buffer: &A::Buffer, n: usize| self.gpu.borrow().read::<f32>(&buffer, &settled)[slot * n..(slot + 1) * n].to_vec();
        let (mut keys, mut values, mut index_keys, mut index_blocks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if kv {
            let row = self.target.config.attn().kv_heads() * self.target.config.attn().head();
            let positions = self.history[slot].len();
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
            tokens: self.history[slot].clone(),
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
        self.settled = self.settle()?;
        let (conv, ssm, ple) = self.state_sizes();
        self.gpu.borrow().write::<f32>(&mut self.target.state.conv, &self.settled)[slot * conv..(slot + 1) * conv].copy_from_slice(&snapshot.conv);
        self.gpu.borrow().write::<u16>(&mut self.target.state.ssm, &self.settled)[slot * ssm..(slot + 1) * ssm].copy_from_slice(&snapshot.ssm);
        self.gpu.borrow().write::<f32>(&mut self.target.state.ple, &self.settled)[slot * ple..(slot + 1) * ple].copy_from_slice(&snapshot.ple);
        if !snapshot.keys.is_empty() {
            let row = self.target.config.attn().kv_heads() * self.target.config.attn().head();
            let positions = snapshot.tokens.len();
            let len = positions * row;
            for layer in 0..self.target.qsa_layers {
                let at = (slot * self.target.qsa_layers + layer) * self.target.context * row;
                let from = layer * len..(layer + 1) * len;
                self.gpu.borrow().write::<u16>(&mut self.target.state.keys, &self.settled)[at..at + len].copy_from_slice(&snapshot.keys[from.clone()]);
                self.gpu.borrow().write::<u16>(&mut self.target.state.values, &self.settled)[at..at + len].copy_from_slice(&snapshot.values[from]);
                if self.target.indexer {
                    let (len, at) = (positions * IDX_DIM, (slot * self.target.qsa_layers + layer) * self.target.context * IDX_DIM);
                    self.gpu.borrow().write::<u16>(&mut self.target.state.index_keys, &self.settled)[at..at + len]
                        .copy_from_slice(&snapshot.index_keys[layer * len..(layer + 1) * len]);
                    let (len, at) = (positions / IDX_BLOCK * IDX_DIM, at / IDX_BLOCK);
                    self.gpu.borrow().write::<u16>(&mut self.target.state.index_blocks, &self.settled)[at..at + len]
                        .copy_from_slice(&snapshot.index_blocks[layer * len..(layer + 1) * len]);
                }
            }
        }
        self.history[slot].clone_from(&snapshot.tokens);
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
        let vectors = self.gpu.borrow().read::<f32>(self.target.weights.vectors(), &self.settled);
        let vector = |found: Result<TargetVector, AppError>| -> Result<&[f32]> {
            let at = found.legacy()?.offset() / 4;
            Ok(&vectors[at..at + dim])
        };
        let (q_norm, k_norm) = (vector(indexer.q_norm())?, vector(indexer.k_norm())?);
        let rope = self.gpu.borrow().read::<f32>(&self.target.rope, &self.settled);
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
        let qraw = self.gpu.borrow().read::<f32>(&self.target.a.index_qraw, &self.settled);
        let gpu_q = self.gpu.borrow().read::<u16>(&self.target.a.index_q, &self.settled);
        let infos = self.gpu.borrow().read::<Row>(&self.target.a.rows, &self.settled);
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
        let keys =
            &self.gpu.borrow().read::<u16>(&self.target.state.index_keys, &self.settled)[(slot * self.target.qsa_layers + layer) * self.target.context * dim..];
        let blocks = &self.gpu.borrow().read::<u16>(&self.target.state.index_blocks, &self.settled)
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
        let scores = self.gpu.borrow().read::<f32>(&self.target.a.index_scores, &self.settled);
        let lists = self.gpu.borrow().read::<u32>(&self.target.a.index_lists, &self.settled);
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
        let queries = self.gpu.borrow().read::<f32>(&self.target.a.queries, &self.settled);
        let qg = self.gpu.borrow().read::<f32>(&self.target.a.qg, &self.settled);
        let attn = self.gpu.borrow().read::<f32>(&self.target.a.attn, &self.settled);
        let cache = (slot * self.target.qsa_layers + layer) * self.target.context * kv_width;
        let half = |h: &u16| half::f16::from_bits(*h).to_f32();
        let kc: Vec<f32> =
            self.gpu.borrow().read::<u16>(&self.target.state.keys, &self.settled)[cache..cache + positions * kv_width].iter().map(half).collect();
        let vc: Vec<f32> =
            self.gpu.borrow().read::<u16>(&self.target.state.values, &self.settled)[cache..cache + positions * kv_width].iter().map(half).collect();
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
        &self.gpu.borrow().read::<f32>(&self.target.a.mixed, &self.settled)[t * e..(t + 1) * e]
    }

    /// The logits of row `t` of the last cycle.
    pub fn logits(&self, t: usize) -> &[f32] {
        let v = self.target.config.vocab();
        &self.gpu.borrow().read::<f32>(&self.target.a.logits, &self.settled)[t * v..(t + 1) * v]
    }

    /// The draft's inputs of the last cycle: `[row][capture][embd]`.
    pub fn captures(&self) -> &A::Buffer {
        &self.target.a.captures
    }

    /// The experts chosen for row `t` of the last cycle at layer `il`.
    pub fn routes(&self, il: usize, t: usize) -> Vec<u32> {
        let used = self.target.config.moe().used();
        let all = self.gpu.borrow().read::<u32>(&self.target.a.route, &self.settled);
        let at = (il * MAX_ROWS + t) * used * 2;
        all[at..at + 2 * used].iter().step_by(2).copied().collect()
    }

    /// The taps of row `t` of the last cycle: `[tap][embd]`.
    pub fn taps(&self, t: usize) -> &[f32] {
        let n = self.target.taps.len().max(1) * self.target.config.embd();
        &self.gpu.borrow().read::<f32>(&self.target.a.taps, &self.settled)[t * n..(t + 1) * n]
    }

    /// Runs one cycle on `rows` (slot, token): the rows of a slot must be consecutive, and
    /// they continue its stream in order. Returns where the time went and the greedy next
    /// token of each row that gets the head (`heads`), in order; `logits` gives their logits.
    /// A cycle that verifies a draft leaves the recurrent states as they were; `commit` then
    /// keeps the accepted rows of each slot.
    pub fn cycle(&mut self, rows: &[(usize, u32)], verify: bool, heads: Heads) -> Result<(CycleTime, Vec<u32>)> {
        let begun = Instant::now();
        ensure!(!rows.is_empty() && rows.len() <= MAX_ROWS, "a cycle runs 1 to {MAX_ROWS} rows");
        ensure!(
            rows.len() <= VERIFY_ROWS || (!verify && heads == Heads::Last),
            "a cycle that verifies or gets the head on every row runs at most {VERIFY_ROWS} rows"
        );
        ensure!(self.verified.is_none(), "the last cycle verified a draft: commit it first");
        if let Some(recorder) = self.gpu.get_mut().recorder() {
            let tokens: Vec<Vec<u32>> = rows.chunk_by(|a, b| a.0 == b.0).map(|run| run.iter().map(|&(_, token)| token).collect()).collect();
            let slots: Vec<TraceSlot<'_>> = rows
                .chunk_by(|a, b| a.0 == b.0)
                .zip(&tokens)
                .map(|(run, tokens)| TraceSlot::new(run[0].0, self.history.get(run[0].0).map_or(0, Vec::len), tokens))
                .collect();
            let heads = if heads == Heads::Every { TraceHeads::Every } else { TraceHeads::Last };
            recorder.cycle(&TraceCycle::new(heads, &slots, verify));
        }
        self.settled = self.settle()?;
        let lengths: Vec<usize> = (0..self.target.slots).map(|slot| self.history[slot].len()).collect();
        let mut groups: Vec<Group> = Vec::new();
        let mut infos = Vec::with_capacity(rows.len());
        for (t, &(slot, token)) in rows.iter().enumerate() {
            ensure!(slot < self.target.slots, "no slot {slot}");
            match groups.last_mut() {
                Some(g) if g.slot == slot as u32 => g.count += 1,
                _ => {
                    ensure!(!groups.iter().any(|g| g.slot == slot as u32), "the rows of a stream must be consecutive");
                    groups.push(Group { slot: slot as u32, first: t as u32, count: 1, unused: 0 });
                }
            }
            let pos = self.history[slot].len();
            ensure!(pos < self.target.context, "slot {slot} is full ({} positions)", self.target.context);
            self.history[slot].push(token);
            infos.push(Row { slot: slot as u32, pos: pos as u32 });
        }
        self.inputs(rows, &infos, &groups)?;
        if verify {
            self.verified = Some(groups.iter().map(|g| (*g, lengths[g.slot as usize])).collect());
        }
        let inputs = begun.elapsed().as_secs_f64();

        let n = rows.len();
        let verify = u32::from(verify);
        // The most complete blocks of a row: past IDX_TOP, the row attends sparsely.
        let blocks = infos.iter().map(|r| (r.pos as usize + 1) / IDX_BLOCK).max().unwrap_or(0);
        let mut cmd = self.commands()?;
        for il in 0..self.target.config.layers() {
            if matches!(il, 1 | 4 | 10 | 20) {
                // The GPU starts on the first layers while the next ones are encoded.
                self.gpu.get_mut().send(&mut cmd).legacy()?;
            }
            let layer = self.target.weights.layer(il);
            if let Some(ple) = layer.ple() {
                self.ple(&mut cmd, ple, n, groups.len(), verify)?;
            }
            self.hc_mix(&mut cmd, layer.hc_attn(), n)?;
            if let Some(k) = self.target.captures.iter().position(|&id| id + 1 == il) {
                let step = Step { width: self.target.captures.len() as u32, layer: k as u32, ..Step::default() };
                self.labelled(
                    &mut cmd,
                    "",
                    Kernel::Model(ModelKernel::Capture),
                    &[(&self.target.a.mixed).into(), (&self.target.a.captures).into()],
                    step,
                    Launch::new([self.target.config.embd() / 256, n, 1], [256, 1, 1], 0),
                )?;
            }
            match layer.mixer() {
                MixerWeights::Gdn(gdn) => self.gdn(&mut cmd, il, gdn, n, groups.len(), verify)?,
                MixerWeights::Qsa(qsa) => self.qsa(&mut cmd, il, qsa, n, blocks)?,
            }
            self.combine(&mut cmd, layer.hc_attn(), false, n)?;
            self.hc_mix(&mut cmd, layer.hc_ffn(), n)?;
            self.ffn(&mut cmd, il, layer.ffn(), n)?;
            self.combine(&mut cmd, layer.hc_ffn(), true, n)?;
            if let Some(k) = self.target.taps.iter().position(|&l| l == il) {
                let step = Step { width: self.target.taps.len() as u32, layer: k as u32, ..Step::default() };
                self.labelled(
                    &mut cmd,
                    "",
                    Kernel::Model(ModelKernel::HcTap),
                    &[(&self.target.a.res).into(), (&self.target.a.taps).into()],
                    step,
                    Launch::new([self.target.config.embd() / 256, n, 1], [256, 1, 1], 0),
                )?;
            }
        }
        self.hc_mix(&mut cmd, self.target.weights.head().hc(), n)?;
        let headed = match heads {
            Heads::Every => {
                self.linear(&mut cmd, self.target.weights.head().output(), &self.target.a.mixed, &self.target.a.logits, n)?;
                n
            }
            Heads::Last => {
                let last: Vec<u32> = groups.iter().map(|g| g.first + g.count - 1).collect();
                self.gpu.borrow().write::<u32>(&mut self.target.a.head_rows, &self.settled)[..last.len()].copy_from_slice(&last);
                let binds = [(&self.target.a.mixed).into(), (&self.target.a.head_in).into(), (&self.target.a.head_rows).into()];
                let launch = Launch::new([self.target.config.embd() / 256, last.len(), 1], [256, 1, 1], 0);
                self.labelled(&mut cmd, "", Kernel::Model(ModelKernel::GatherRows), &binds, Step::default(), launch)?;
                self.linear(&mut cmd, self.target.weights.head().output(), &self.target.a.head_in, &self.target.a.logits, last.len())?;
                last.len()
            }
        };
        let step = Step { width: self.target.config.vocab() as u32, ..Step::default() };
        self.labelled(
            &mut cmd,
            "",
            Kernel::Model(ModelKernel::Argmax),
            &[(&self.target.a.logits).into(), (&self.target.a.tokens).into()],
            step,
            Launch::linear(headed, 1024),
        )?;
        let encode = begun.elapsed().as_secs_f64() - inputs;
        let (settled, timing) = self.finish(cmd)?;
        self.settled = settled;
        let gpu = self.gpu.get_mut();
        if gpu.recorder().is_some() {
            let tokens = gpu.read::<u32>(&self.target.a.tokens, &self.settled);
            if let Some(recorder) = gpu.recorder() {
                recorder.cycle_end(&tokens[..headed]);
            }
        }
        let wait = begun.elapsed().as_secs_f64() - inputs - encode;
        let time = CycleTime { inputs, encode, wait, gpu: timing.seconds() };
        Ok((time, self.gpu.borrow().read::<u32>(&self.target.a.tokens, &self.settled)[..headed].to_vec()))
    }

    /// Writes the CPU-side inputs: the embedding of each row into its streams, the PLE table
    /// rows of each row, and the row and group descriptions. The scattered table rows are
    /// first all asked for, so that their reads from the disk overlap.
    fn inputs(&mut self, rows: &[(usize, u32)], infos: &[Row], groups: &[Group]) -> Result<()> {
        let (e, streams) = (self.target.config.embd(), self.target.config.streams());
        let heads = self.target.config.ple().heads();
        self.ple_rows.clear();
        self.ple_rows.resize(infos.len() * heads, 0);
        for (info, table_rows) in infos.iter().zip(self.ple_rows.chunks_exact_mut(heads)) {
            self.target.config.ple().rows(&self.history[info.slot as usize], info.pos as usize, table_rows);
        }
        for (&(_, token), table_rows) in rows.iter().zip(self.ple_rows.chunks_exact(heads)) {
            self.target.target_file.prefetch(token, table_rows).legacy()?;
        }
        let res = self.gpu.borrow().write::<f32>(&mut self.target.a.res, &self.settled);
        let mut row = vec![0f32; e];
        for (t, &(_, token)) in rows.iter().enumerate() {
            self.target.target_file.embedding_row(token, &mut row).legacy()?;
            for s in 0..streams {
                res[(t * streams + s) * e..][..e].copy_from_slice(&row);
            }
        }
        let emb = self.gpu.borrow().write::<f32>(&mut self.target.a.emb, &self.settled);
        for (t, table_rows) in self.ple_rows.chunks_exact(heads).enumerate() {
            self.target.target_file.ple_rows(table_rows, &mut emb[t * e..][..heads * self.target.config.ple().head()]).legacy()?;
        }
        self.gpu.borrow().write::<Row>(&mut self.target.a.rows, &self.settled)[..infos.len()].copy_from_slice(infos);
        self.gpu.borrow().write::<Group>(&mut self.target.a.groups, &self.settled)[..groups.len()].copy_from_slice(groups);
        Ok(())
    }

    /// Asks the system to start reading the table rows of `tokens[positions]`, which a later
    /// cycle of the stream of `tokens` will read: the 16 PLE rows of a token lie anywhere in a
    /// table of 11.5 GB, and come from the disk unless the system keeps them. Sent while the
    /// GPU runs the cycle before, the reads overlap with it.
    pub fn prefetch(&self, tokens: &[u32], positions: std::ops::Range<usize>) -> Result<()> {
        let mut table_rows = vec![0usize; self.target.config.ple().heads()];
        for pos in positions {
            self.target.config.ple().rows(tokens, pos, &mut table_rows);
            self.target.target_file.prefetch(tokens[pos], &table_rows).legacy()?;
        }
        Ok(())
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

    /// `value`, or V1's failure on a kernel that the library does not hold, which V1 looked up by the name `name`
    /// renders: a half expert kernel of a format that is not an iq format, or a glu kernel of more than 8 rows.
    fn held<T>(value: Option<T>, name: impl FnOnce() -> String) -> Result<T> {
        value.or_fail(TARGET_KERNEL_MISSING, || format!("no kernel named {}", name())).legacy()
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

    /// Waits for the GPU to finish the last `commit`.
    fn settle(&self) -> Result<GpuSettled> {
        let pending = self.committing.borrow_mut().take();
        self.gpu.borrow_mut().settle(pending).legacy()
    }

    /// Runs `cmd` and waits for it; in profile mode, its dispatches add to the profile.
    pub(crate) fn finish(&self, cmd: GpuCommands<A>) -> Result<(GpuSettled, GpuTiming)> {
        self.gpu.borrow_mut().finish(cmd).legacy()
    }

    /// The proof of the last wait, for the host reads and writes between cycles.
    pub(crate) fn settled(&self) -> &GpuSettled {
        &self.settled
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

    /// `y = x W^T` for the `n` rows of `x`, `W` a matrix of the trunk's or the head's tables.
    fn linear<'b>(
        &self,
        cmd: &mut GpuCommands<A>,
        matrix: TargetMatrix,
        x: impl Into<Bind<'b, A::Buffer>>,
        y: impl Into<Bind<'b, A::Buffer>>,
        n: usize,
    ) -> Result<()>
    where
        A::Buffer: 'b,
    {
        self.target.linear.encode(&mut self.gpu.borrow_mut(), cmd, self.target.weights.linear(matrix), x.into(), y.into(), n, &self.target.a.none).legacy()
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

    /// The hyper-connection mixer: the block input `mixed` and, in `lo`, the inject weights.
    fn hc_mix(&self, cmd: &mut GpuCommands<A>, hc: &HcWeights, n: usize) -> Result<()> {
        let a = &self.target.a;
        let c = &self.target.config;
        let step = Step { eps: c.eps(), ..Step::default() };
        let binds = [(&a.res).into(), self.target.weights.vector(hc.norm()), (&a.xn).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::HcNorm), &binds, step, Launch::new([c.streams(), n, 1], [256, 1, 1], 0))?;
        self.linear(cmd, hc.down(), &a.xn, &a.lo, n)?;
        let d = hc.down().matrix();
        let scale = 1.0 / c.streams() as f32;
        let step = Step { width: d.rows() as u32, rank: c.hc_rank() as u32, scale, ..Step::default() };
        self.labelled(cmd, "", Kernel::Model(ModelKernel::HcAct), &[(&a.lo).into(), (&a.act).into()], step, Launch::linear(n, c.hc_rank()))?;
        self.linear(cmd, hc.up(), &a.act, &a.gate, n)?;
        let binds = [(&a.xn).into(), (&a.gate).into(), (&a.mixed).into(), (&a.mixed_h).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::HcMix), &binds, step, Launch::new([c.embd() / 256, n, 1], [256, 1, 1], 0))
    }

    /// Adds the block output to the streams, with the inject weights of the mixer `hc`.
    fn combine(&self, cmd: &mut GpuCommands<A>, hc: &HcWeights, ffn: bool, n: usize) -> Result<()> {
        let a = &self.target.a;
        let c = &self.target.config;
        let d = hc.down().matrix();
        let step = Step { width: d.rows() as u32, rank: c.hc_rank() as u32, scale: 1.0 / c.streams() as f32, ..Step::default() };
        let (kernel, out) = if ffn { (ModelKernel::HcCombineShared, &a.moe) } else { (ModelKernel::HcCombine, &a.out) };
        let binds = [(&a.res).into(), out.into(), (&a.lo).into(), (&a.shared).into(), (&a.shared_gate).into()];
        self.labelled(cmd, "", Kernel::Model(kernel), &binds, step, Launch::new([c.embd() / 256, n, 1], [256, 1, 1], 0))
    }

    /// The byte offsets of GDN layer `k`'s rows in `qkvz`, `ba` and `co`.
    /// Byte offsets of GDN layer `k`'s rows in `qkvz`, `ba` and `co`: its own place in a
    /// verify cycle, the shared one otherwise.
    fn gdn_rows(&self, k: usize, verify: u32) -> (usize, usize, usize) {
        let g = &self.target.config.gdn();
        let rows = k * VERIFY_ROWS * 4 * verify as usize;
        (rows * (g.conv_dim() + g.value_dim()), rows * 2 * g.value_heads(), rows * g.conv_dim())
    }

    fn gdn(&self, cmd: &mut GpuCommands<A>, il: usize, gdn: &GdnWeights, n: usize, groups: usize, verify: u32) -> Result<()> {
        let a = &self.target.a;
        let k = self.target.kind_index[il];
        let (at_qkvz, at_ba, at_co) = self.gdn_rows(k, verify);
        let (qkvz, ba, co) = (Bind::new(&a.qkvz, at_qkvz), Bind::new(&a.ba, at_ba), Bind::new(&a.co, at_co));
        self.linear(cmd, gdn.qkv_gate(), &a.mixed, qkvz, n)?;
        cmd.overlap();
        self.linear(cmd, gdn.beta_alpha(), &a.mixed, ba, n)?;
        let g = &self.target.config.gdn();
        let step = Step {
            layer: k as u32,
            layers: self.target.gdn_layers as u32,
            eps: self.target.config.eps(),
            scale: 1.0 / (g.head() as f32).sqrt(),
            verify,
            ..Step::default()
        };
        let binds = [qkvz, self.target.weights.vector(gdn.conv()), (&self.target.state.conv).into(), co, (&a.groups).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::GdnConv), &binds, step, Launch::new([g.conv_dim() / 256, groups, 1], [256, 1, 1], 0))?;
        let (gd, qk) = ((&a.gdn_gd).into(), (&a.gdn_qk).into());
        let binds = [co, ba, self.target.weights.vector(gdn.dt_bias()), self.target.weights.vector(gdn.a()), gd, qk];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::GdnPrep), &binds, step, Launch::linear(n, 32 * g.key_heads()))?;
        let binds = [co, gd, qk, (&self.target.state.ssm).into(), (&a.gdn_y).into(), (&a.groups).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::GdnStep), &binds, step, Launch::new([g.value_heads(), groups, 1], [GDN_THREADS, 1, 1], 0))?;
        let binds = [qkvz, self.target.weights.vector(gdn.norm()), (&a.gdn_y).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::GdnGate), &binds, step, Launch::new([n, g.value_heads(), 1], [32, 1, 1], 0))?;
        self.linear(cmd, gdn.out(), &a.gdn_y, &a.out, n)
    }

    /// Keeps the first `count` rows of each slot `(slot, count)` of the last cycle, which
    /// verified a draft: the recurrent states move past them and the slot's stream ends
    /// after them. A slot of that cycle left out keeps none of its rows.
    pub fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<()> {
        let verified = self.verified.take().context("the last cycle verified no draft")?;
        self.settled = self.settle()?;
        let mut groups = Vec::new();
        for &(group, length) in &verified {
            let slot = group.slot as usize;
            let count = accepted.iter().find(|&&(s, _)| s == slot).map_or(0, |&(_, c)| c);
            ensure!(count <= group.count as usize, "slot {slot} ran {} rows, not {count}", group.count);
            self.history[slot].truncate(length + count);
            if count > 0 {
                groups.push(Group { count: count as u32, ..group });
            }
        }
        if groups.is_empty() {
            return Ok(());
        }
        self.gpu.borrow().write::<Group>(&mut self.target.a.groups, &self.settled)[..groups.len()].copy_from_slice(&groups);
        let (a, c) = (&self.target.a, &self.target.config);
        let g = &c.gdn();
        // A profile times each dispatch on the main queue.
        let side = groups.len() >= SIDE_COMMIT_SLOTS && !self.gpu.borrow().profiling();
        let mut cmd = if side { self.gpu.borrow_mut().commands(GpuQueue::Side).legacy()? } else { self.commands()? };
        let step = Step { width: VERIFY_ROWS as u32, layers: self.target.gdn_layers as u32, eps: c.eps(), ..Step::default() };
        let binds = [(&a.qkvz).into(), (&self.target.state.conv).into(), (&a.groups).into()];
        self.labelled(
            &mut cmd,
            "",
            Kernel::Model(ModelKernel::GdnConvCommit),
            &binds,
            step,
            Launch::new([g.conv_dim() / 256, groups.len(), self.target.gdn_layers], [256, 1, 1], 0),
        )?;
        let binds = [
            (&a.co).into(),
            (&a.ba).into(),
            self.target.weights.vectors().into(),
            (&self.target.gdn_vectors).into(),
            (&self.target.state.ssm).into(),
            (&a.groups).into(),
        ];
        let launch = Launch::new([g.value_heads(), groups.len(), self.target.gdn_layers], [GDN_THREADS, 1, 1], 0);
        self.labelled(&mut cmd, "", Kernel::Model(ModelKernel::GdnReplay), &binds, step, launch)?;
        let binds = [(&self.target.state.ple).into(), (&a.ple_stash).into(), (&a.groups).into()];
        let width = c.streams() * c.embd();
        self.labelled(
            &mut cmd,
            "",
            Kernel::Model(ModelKernel::PleCommit),
            &binds,
            Step::default(),
            Launch::new([width / 256, groups.len(), 1], [256, 1, 1], 0),
        )?;
        // The next use of the state waits for the replay: on the side queue, the GPU runs it
        // while the draft ingests the rows and proposes the next blocks. A profile waits.
        if self.gpu.borrow().profiling() {
            self.settled = self.finish(cmd)?.0;
        } else {
            *self.committing.borrow_mut() = Some(self.gpu.borrow_mut().commit(cmd));
        }
        Ok(())
    }

    /// A QSA layer on `n` rows, whose rows have at most `blocks` complete blocks.
    fn qsa(&self, cmd: &mut GpuCommands<A>, il: usize, qsa: &QsaWeights, n: usize, blocks: usize) -> Result<()> {
        let a = &self.target.a;
        self.linear(cmd, qsa.q(), &a.mixed, &a.qg, n)?;
        cmd.overlap();
        self.linear(cmd, qsa.k(), &a.mixed, &a.kx, n)?;
        cmd.overlap();
        self.linear(cmd, qsa.v(), &a.mixed, &a.vx, n)?;
        if self.target.indexer {
            cmd.overlap();
            self.linear(cmd, qsa.indexer().q_proj().legacy()?, &a.mixed, &a.index_qraw, n)?;
            cmd.overlap();
            self.linear(cmd, qsa.indexer().k_proj().legacy()?, &a.mixed, &a.index_kraw, n)?;
        }
        let at = &self.target.config.attn();
        let step = Step {
            layer: self.target.kind_index[il] as u32,
            layers: self.target.qsa_layers as u32,
            context: self.target.context as u32,
            eps: self.target.config.eps(),
            scale: 1.0 / (at.head() as f32).sqrt(),
            ..Step::default()
        };
        let binds = [
            (&a.qg).into(),
            (&a.kx).into(),
            (&a.vx).into(),
            self.target.weights.vector(qsa.q_norm()),
            self.target.weights.vector(qsa.k_norm()),
            (&self.target.rope).into(),
            (&a.queries).into(),
            (&self.target.state.keys).into(),
            (&self.target.state.values).into(),
            (&a.rows).into(),
        ];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaPrep), &binds, step, Launch::linear(n, 32 * (at.heads() + at.kv_heads())))?;
        if self.target.indexer {
            let binds = [
                (&a.index_qraw).into(),
                (&a.index_kraw).into(),
                self.target.weights.vector(qsa.indexer().q_norm().legacy()?),
                (&self.target.rope).into(),
                (&a.index_q).into(),
                (&self.target.state.index_keys).into(),
                (&a.rows).into(),
            ];
            self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaIndexPrep), &binds, step, Launch::linear(n, 32 * (IDX_HEADS + 1)))?;
            let binds = [
                (&self.target.state.index_keys).into(),
                self.target.weights.vector(qsa.indexer().k_norm().legacy()?),
                (&self.target.rope).into(),
                (&self.target.state.index_blocks).into(),
                (&a.rows).into(),
            ];
            self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaIndexPool), &binds, step, Launch::linear(n, 32))?;
            if blocks > IDX_TOP {
                let binds = [(&a.index_q).into(), (&self.target.state.index_blocks).into(), (&a.index_scores).into(), (&a.rows).into()];
                let launch = Launch::new([blocks.div_ceil(128), n, 1], [128, 1, 1], 0);
                self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaIndexScore), &binds, step, launch)?;
                let binds = [(&a.index_scores).into(), (&a.index_lists).into(), (&a.rows).into()];
                self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaIndexSelect), &binds, step, Launch::linear(n, 256))?;
            }
        }
        // The positions of the longest row, in chunks of whole steps: no more chunks than it
        // has steps, nor than ATT_SIMD_GROUPS asks. A single chunk writes the attention itself.
        let positions = (blocks * IDX_BLOCK + IDX_BLOCK).min(IDX_TOP * IDX_BLOCK + IDX_BLOCK - 1);
        let chunks = positions.div_ceil(ATT_STEP).min(ATT_CHUNKS).min(ATT_SIMD_GROUPS.div_ceil(at.kv_heads() * n));
        let step = Step { width: chunks as u32, ..step };
        let binds = [
            (&a.queries).into(),
            (&self.target.state.keys).into(),
            (&self.target.state.values).into(),
            (&a.attn_part).into(),
            (&a.attn_ml).into(),
            (&a.rows).into(),
            (&a.index_lists).into(),
            (&a.qg).into(),
            (&a.attn).into(),
        ];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaAttend), &binds, step, Launch::new([at.kv_heads(), n, chunks], [32, 1, 1], 0))?;
        if chunks > 1 {
            let binds = [(&a.attn_part).into(), (&a.attn_ml).into(), (&a.qg).into(), (&a.attn).into()];
            self.labelled(cmd, "", Kernel::Model(ModelKernel::QsaCombine), &binds, step, Launch::new([at.heads(), n, 1], [32, 1, 1], 0))?;
        }
        self.linear(cmd, qsa.output(), &a.attn, &a.out, n)
    }

    fn ffn(&self, cmd: &mut GpuCommands<A>, il: usize, ffn: &FfnWeights, n: usize) -> Result<()> {
        let a = &self.target.a;
        let used = self.target.config.moe().used();
        self.linear(cmd, ffn.gate_inp(), &a.mixed, &a.router, n)?;
        // The shared expert depends on `mixed` alone: it runs alongside the routed experts.
        let activate = self.shared_gate_up(cmd, ffn, n)?;
        // Each layer keeps its routes for the cycle: `routes` reads them afterwards.
        let route = Bind::new(&a.route, il * MAX_ROWS * used * 2 * 4);
        let binds = [(&a.router).into(), (&a.mixed).into(), self.target.weights.vector(ffn.gate_inp_shexp()), route, (&a.shared_gate).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::MoeRoute), &binds, Step::default(), Launch::linear(n, 256))?;
        if let Some(total) = activate {
            cmd.overlap();
            let step = Step { width: total as u32, ..Step::default() };
            self.labelled(
                cmd,
                "",
                Kernel::Model(ModelKernel::SiluMul),
                &[(&a.shared_h).into(), (&a.shared_u).into()],
                step,
                Launch::linear(total.div_ceil(256), 256),
            )?;
        }

        let (gate, up, down) = (ffn.gate_exps().matrix(), ffn.up_exps().matrix(), ffn.down_exps().matrix());
        let params = |m: &WeightMatrix| ColumnParams {
            in_dim: m.columns() as u32,
            out_dim: m.rows() as u32,
            rows: 1,
            in_stride: m.columns() as u32,
            out_stride: m.rows() as u32,
            expert_words: m.words() as u32,
            expert_meta: m.scales() as u32,
            used: used as u32,
        };
        let ((gc, gm), (uc, um), (dc, dm)) =
            (self.target.weights.codes(ffn.gate_exps()), self.target.weights.codes(ffn.up_exps()), self.target.weights.codes(ffn.down_exps()));
        let (x, mid) = if self.target.half_experts { (&a.mixed_h, &a.experts_h) } else { (&a.mixed, &a.experts) };
        let shared_down = |cmd: &mut GpuCommands<A>| {
            cmd.overlap();
            self.linear(cmd, ffn.down_shexp(), &a.shared_h, &a.shared, n)
        };
        if n >= GROUPED_ROWS {
            // Rows that share an expert share the decoding of its weights.
            let pairs = n * used;
            let step = Step { width: pairs as u32, ..Step::default() };
            let slices = Launch::new([pairs.div_ceil(GROUP_SLICE), 1, 1], [GROUP_SLICE, 1, 1], 0);
            let (counts, base, ranks) = ((&a.group_counts).into(), (&a.group_base).into(), (&a.group_ranks).into());
            self.labelled(cmd, "", Kernel::Model(ModelKernel::MoeCount), &[route, counts, ranks], step, slices)?;
            let tiles = (&a.group_tiles).into();
            self.labelled(
                cmd,
                "",
                Kernel::Model(ModelKernel::MoeScan),
                &[counts, base, (&a.plan).into(), tiles],
                step,
                Launch::linear(1, self.target.config.moe().experts()),
            )?;
            self.labelled(cmd, "", Kernel::Model(ModelKernel::MoePlace), &[route, base, ranks, (&a.plan).into()], step, slices)?;
            shared_down(cmd)?;
            let most = pairs.min(self.target.config.moe().experts());
            // Several pairs per expert: tiles of pairs of one expert multiply them.
            let staged = |m: &WeightMatrix| {
                self.target.half_experts && n >= self.target.tile_rows && m.format().expert_half().is_some() && m.padded_rows().is_multiple_of(128)
            };
            // The tiles of a few pairs multiply them one by one (`expert_thin_*`), alongside.
            let stage = |cmd: &mut GpuCommands<A>,
                         m: &WeightMatrix,
                         (codes, meta): (Bind<'_, A::Buffer>, Bind<'_, A::Buffer>),
                         part: ExpertPart,
                         x: Bind<'_, A::Buffer>,
                         out: Bind<'_, A::Buffer>| {
                let launch = Launch::new([m.padded_rows() / 128, pairs / TILE_PAIRS + most, 1], [128, 1, 1], 0);
                let binds = [codes, meta, x, out, (&a.plan).into(), route, (&a.experts).into(), tiles];
                let format = Self::held(m.format().expert_half(), || format!("expert_stage_{part}_{}", m.format()))?;
                let label = match part {
                    ExpertPart::Gate => "experts gate",
                    ExpertPart::Up => "experts up",
                    ExpertPart::Down => "experts down",
                };
                self.labelled(cmd, label, Kernel::Column(ColumnKernel::ExpertStage(part, format)), &binds, params(m), launch)?;
                cmd.overlap();
                self.labelled(cmd, label, Kernel::Column(ColumnKernel::ExpertThin(part, format)), &binds, params(m), launch)
            };
            let (batch, wide) = if n >= WIDE_ROWS { (8, ExpertBatch::B8) } else { (4, ExpertBatch::B4) };
            if staged(&gate) {
                stage(cmd, &gate, (gc, gm), ExpertPart::Gate, x.into(), (&a.experts).into())?;
                stage(cmd, &up, (uc, um), ExpertPart::Up, x.into(), (&a.experts_h).into())?;
            } else {
                let sgs = (gate.columns() / 256).min(4);
                let binds = [gc, gm, uc, um, x.into(), mid.into(), (&a.plan).into()];
                let launch = Launch::new([gate.padded_rows() / 32, most, 1], [32 * sgs, 1, 1], sgs * batch * 2 * 32 * 4);
                let kernel = if self.target.half_experts {
                    ColumnKernel::ExpertGluGroupedHalf(
                        Self::held(gate.format().expert_half(), || format!("expert_glu_grouped_h_{}{wide}", gate.format()))?,
                        wide,
                    )
                } else {
                    ColumnKernel::ExpertGluGrouped(gate.format(), wide)
                };
                self.labelled(cmd, "experts gate+up", Kernel::Column(kernel), &binds, params(&gate), launch)?;
            }
            if staged(&down) {
                stage(cmd, &down, (dc, dm), ExpertPart::Down, mid.into(), (&a.parts).into())?;
            } else {
                let sgs = (down.columns() / 256).min(4);
                let binds = [dc, dm, mid.into(), (&a.parts).into(), route, (&a.plan).into()];
                let launch = Launch::new([down.padded_rows() / 32, most, 1], [32 * sgs, 1, 1], sgs * batch * 32 * 4);
                let kernel = if self.target.half_experts {
                    ColumnKernel::ExpertDownGroupedHalf(
                        Self::held(down.format().expert_half(), || format!("expert_down_grouped_h_{}{wide}", down.format()))?,
                        wide,
                    )
                } else {
                    ColumnKernel::ExpertDownGrouped(down.format(), wide)
                };
                self.labelled(cmd, "experts down", Kernel::Column(kernel), &binds, params(&down), launch)?;
            }
            let launch = Launch::new([self.target.config.embd() / 256, n, 1], [256, 1, 1], 0);
            self.labelled(cmd, "", Kernel::Model(ModelKernel::MoeSum), &[(&a.parts).into(), (&a.moe).into()], Step::default(), launch)
        } else {
            let sgs = (gate.columns() / 256).min(4);
            let binds = [gc, gm, uc, um, x.into(), mid.into(), route];
            let launch = Launch::new([gate.padded_rows() / 32, n * used, 1], [32 * sgs, 1, 1], sgs * 2 * 32 * 4);
            let kernel = if self.target.half_experts {
                ColumnKernel::ExpertGluHalf(Self::held(gate.format().expert_half(), || format!("expert_glu_h_{}", gate.format()))?)
            } else {
                ColumnKernel::ExpertGlu(gate.format())
            };
            self.labelled(cmd, "experts gate+up", Kernel::Column(kernel), &binds, params(&gate), launch)?;
            shared_down(cmd)?;
            let binds = [dc, dm, mid.into(), (&a.moe).into(), route];
            let launch = Launch::new([down.padded_rows() / 32, n, 1], [32 * used, 1, 1], used * 32 * 4);
            let kernel = if self.target.half_experts {
                ColumnKernel::ExpertDownHalf(Self::held(down.format().expert_half(), || format!("expert_down_h_{}", down.format()))?)
            } else {
                ColumnKernel::ExpertDown(down.format())
            };
            self.labelled(cmd, "experts down", Kernel::Column(kernel), &binds, params(&down), launch)
        }
    }

    /// The shared expert's gate and up projections, encoded to run alongside the dispatch
    /// before them. The fused kernel applies silu(gate) * up itself; the tiled path returns
    /// the number of values that `silu_mul` must still combine.
    fn shared_gate_up(&self, cmd: &mut GpuCommands<A>, ffn: &FfnWeights, n: usize) -> Result<Option<usize>> {
        let a = &self.target.a;
        let sg = ffn.gate_shexp().matrix();
        if n > 4 && sg.format().frag().is_some() {
            cmd.overlap();
            self.linear(cmd, ffn.gate_shexp(), &a.mixed, &a.shared_h, n)?;
            cmd.overlap();
            self.linear(cmd, ffn.up_shexp(), &a.mixed, &a.shared_u, n)?;
            return Ok(Some(n * sg.rows()));
        }
        let r = n.next_power_of_two();
        let kernel = Kernel::Column(ColumnKernel::Glu(sg.format(), Self::held(ColumnRows::from_count(r), || format!("glu_{}_r{r}", sg.format()))?));
        let most = self.gpu.borrow_mut().max_threads(kernel).legacy()? as usize / 32;
        let sgs = (sg.columns() / 256).min(8).min(16384 / (2 * r * 128)).min(most);
        let params = ColumnParams {
            in_dim: sg.columns() as u32,
            out_dim: sg.rows() as u32,
            rows: n as u32,
            in_stride: sg.columns() as u32,
            out_stride: sg.rows() as u32,
            expert_words: 0,
            expert_meta: 0,
            used: 1,
        };
        let ((gc, gm), (uc, um)) = (self.target.weights.codes(ffn.gate_shexp()), self.target.weights.codes(ffn.up_shexp()));
        let binds = [gc, gm, uc, um, (&a.mixed).into(), (&a.shared_h).into(), (&a.none).into()];
        let launch = Launch::new([sg.padded_rows() / 32, 1, 1], [32 * sgs, 1, 1], sgs * 2 * r * 32 * 4);
        cmd.overlap();
        self.labelled(cmd, "shared gate+up", kernel, &binds, params, launch)?;
        Ok(None)
    }

    fn ple(&self, cmd: &mut GpuCommands<A>, ple: &PleWeights, n: usize, groups: usize, verify: u32) -> Result<()> {
        let a = &self.target.a;
        self.linear(cmd, ple.key(), &a.emb, &a.ple_key, n)?;
        self.linear(cmd, ple.value(), &a.emb, &a.ple_value, n)?;
        let (norm_key, norm_query, norm_conv) =
            (self.target.weights.vector(ple.norm_key()), self.target.weights.vector(ple.norm_query()), self.target.weights.vector(ple.norm_conv()));
        // Every row at once: the normalized rows first, which the convolution of the later rows
        // reads; then the history moves past the cycle's rows, unless it verifies a draft.
        let step = Step { width: groups as u32, eps: self.target.config.eps(), ..Step::default() };
        let launch = Launch::new([self.target.config.streams(), n, 1], [256, 1, 1], 0);
        let binds = [(&a.ple_key).into(), (&a.ple_value).into(), (&a.res).into(), norm_key, norm_query, norm_conv, (&a.ple_stash).into()];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::PleNorm), &binds, step, launch).context("PLE")?;
        let binds = [
            (&a.ple_key).into(),
            (&a.ple_value).into(),
            (&a.res).into(),
            norm_key,
            norm_query,
            norm_conv,
            self.target.weights.vector(ple.conv()),
            (&self.target.state.ple).into(),
            (&a.groups).into(),
            (&a.ple_stash).into(),
        ];
        self.labelled(cmd, "", Kernel::Model(ModelKernel::PleApply), &binds, step, launch).context("PLE")?;
        if verify == 0 {
            let binds = [(&self.target.state.ple).into(), (&a.ple_stash).into(), (&a.groups).into()];
            let width = self.target.config.streams() * self.target.config.embd();
            self.labelled(cmd, "", Kernel::Model(ModelKernel::PleCommit), &binds, Step::default(), Launch::new([width / 256, groups, 1], [256, 1, 1], 0))?;
        }
        Ok(())
    }
}
