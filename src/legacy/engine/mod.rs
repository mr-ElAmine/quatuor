//! The GPU forward pass. A cycle runs rows of one or more streams through the trunk and the
//! head in one command buffer and returns the greedy token of each row. Each stream lives
//! in a state slot: its recurrent states, its KV cache, its PLE history and its tokens.
//! The kernels follow the CPU reference (src/reference) operation by operation.

pub mod draft;
pub mod weights;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};

use crate::legacy::formats::gguf::Gguf;
use crate::legacy::formats::quant::dequantize;
use crate::legacy::gpu::{Bind, Buffer, Commands, Gpu, GpuTiming, Launch, Pending};
use crate::legacy::model::config::Config;
use crate::legacy::reference::ple_rows;
use weights::{Matrix, Weights};

/// Rows of one cycle: the column kernels take at most 8.
pub const MAX_ROWS: usize = 1024;

/// Rows of a cycle that verifies a draft or gets the head on every row: such a cycle keeps
/// each GDN layer's rows for the replay, and the logits of all its rows.
pub const VERIFY_ROWS: usize = 128;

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

/// From this many rows on, the expert kernels group the rows by expert. Verify GPU time
/// against 16, measured with the tiles of `STAGE_ROWS_EXPERTS` from as many rows: -2.6 % at 4
/// streams (about 18 rows a cycle, some under 16), -1 % at 2, the same at 1.
const GROUPED_ROWS: usize = 8;

/// The pairs of the route that one threadgroup of `moe_count` and `moe_place` takes
/// (kernels/model.metal, GROUP_SLICE).
const GROUP_SLICE: usize = 256;

/// The pairs of one tile of `expert_stage_*` (kernels/common.h, TILE_PAIRS).
const TILE_PAIRS: usize = 32;

/// The weight formats with a matrix-tile kernel (`column_frag_*`).
const TILE_FORMATS: [&str; 5] = ["f32", "bf16", "q8_0", "q4_k", "q5_k"];

/// The shape of the QSA indexer the kernels are built for (kernels/model.metal, IDX_*).
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const INDEX_BLOCK: usize = 4;
const INDEX_TOP: usize = 512;
/// The chunks the positions a row attends split into at most, in whole steps of 32
/// (kernels/model.metal).
const ATT_CHUNKS: usize = 9;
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

/// Rows from which the half-precision experts of the formats of `STAGE_EXPERT_FORMATS` run on
/// tiles of `TILE_PAIRS` pairs of one expert (`expert_stage_*`), each weight decoded once per
/// tile, and the tiles of a few pairs pair by pair (`expert_thin_*`). Before `expert_thin`,
/// cycle time against the grouped kernels, measured: +4 % at 20 rows, -2 % at 24, -5 % at 32,
/// -19 % at 64, -21 % at 96; with it, the tiles pay from `GROUPED_ROWS` on.
const STAGE_ROWS_EXPERTS: usize = GROUPED_ROWS;

/// The expert formats with a matrix-tile kernel.
const STAGE_EXPERT_FORMATS: [&str; 4] = ["iq2_xxs", "iq2_xs", "iq2_s", "iq1_m"];

/// Formats with a matrix-tile kernel that decodes the weights in half (`column_frag_*_h`).
const HALF_TILE_FORMATS: [&str; 3] = ["q8_0", "q4_k", "q5_k"];

/// Whether `n` rows of a matrix of `out_dim` outputs, of a format of `HALF_TILE_FORMATS`, run
/// on tiles of 64 rows by 64 columns (`column_stage_*`, each weight decoded once per tile)
/// rather than on `column_frag_*_h` (each weight decoded once per 16 rows). Against the
/// latter, with the SIMD groups the engine gives it (`lab column`): from 128 rows, the wide
/// matrices (`attn_qkv_gate`, `attn_q`, the output head) take 9 to 15 % less time, but at 96
/// rows 5 to 7 % more; the matrices of 2 048 outputs or fewer (`ssm_out`, `attn_output`,
/// `ffn_*_shexp`, `attn_k`) gain only from 512 rows (4 to 12 %), and take 10 to 40 % more
/// below 256. The output head, a tile of 64 rows against four groups of 16 rows of the
/// other kernel: 14.1 against 16.6 ms from 49 to 64 rows.
fn stage_rows(n: usize, out_dim: usize) -> bool {
    n >= 512 || (n >= 128 && out_dim >= 4096) || ((49..=64).contains(&n) && out_dim >= 65_536)
}

/// Threads of `gdn_step`: one SIMD group per 8 state columns of a 128-column head.
const GDN_THREADS: usize = 512;

/// Parameters of the column kernels (kernels/column.metal).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ColumnParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub rows: u32,
    pub in_stride: u32,
    pub out_stride: u32,
    pub expert_words: u32,
    pub expert_meta: u32,
    pub used: u32,
}

/// Parameters of the model kernels (kernels/model.metal).
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct Step {
    pub(crate) width: u32,
    rank: u32,
    layer: u32,
    layers: u32,
    context: u32,
    eps: f32,
    scale: f32,
    /// 1 when the cycle verifies a draft: the recurrent states stay as they are.
    verify: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    slot: u32,
    pos: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Group {
    slot: u32,
    first: u32,
    count: u32,
    unused: u32,
}

/// The recurrent states and KV caches of every slot.
struct State {
    /// `[slot][GDN layer][3][conv channels]`
    conv: Buffer,
    /// `[slot][GDN layer][value head][column][row]`
    ssm: Buffer,
    /// `[slot][QSA layer][position][kv heads × head]`, half precision.
    keys: Buffer,
    values: Buffer,
    /// `[slot][QSA layer][position][128]`, bf16: the indexer's raw keys.
    index_keys: Buffer,
    /// `[slot][QSA layer][block][128]`, bf16: the indexer's key of each complete block.
    index_blocks: Buffer,
    /// `[slot][9][streams × embd]`
    ple: Buffer,
}

/// The activations of a cycle, sized for `MAX_ROWS` rows (the logits for `VERIFY_ROWS`).
struct Activations {
    res: Buffer,
    xn: Buffer,
    lo: Buffer,
    act: Buffer,
    gate: Buffer,
    mixed: Buffer,
    /// `mixed` in half precision, the input of the half-precision expert kernels.
    mixed_h: Buffer,
    out: Buffer,
    /// `qkvz`, `ba` and `co` keep each GDN layer's rows (`VERIFY_ROWS` per layer) in a
    /// verify cycle, from which a commit replays the accepted rows; the other cycles share
    /// one place for all layers.
    qkvz: Buffer,
    ba: Buffer,
    co: Buffer,
    /// Per row of a cycle, from `gdn_prep`: (beta, decay) of each value head, and k.q of each
    /// key head.
    gdn_gd: Buffer,
    gdn_qk: Buffer,
    gdn_y: Buffer,
    /// The normalized PLE rows of the cycle.
    ple_stash: Buffer,
    /// `[row][capture][embd]`: the block inputs the draft reads.
    captures: Buffer,
    qg: Buffer,
    kx: Buffer,
    vx: Buffer,
    queries: Buffer,
    attn: Buffer,
    /// `[row][head][chunk][head dims]` and `[row][head][chunk]` (max, sum): the attention of
    /// each chunk of the positions a row attends, before `qsa_combine`.
    attn_part: Buffer,
    attn_ml: Buffer,
    /// The indexer's projections, then its queries (bf16), the scores of each row's complete
    /// blocks and the list of the blocks it attends.
    index_qraw: Buffer,
    index_kraw: Buffer,
    index_q: Buffer,
    index_scores: Buffer,
    index_lists: Buffer,
    router: Buffer,
    route: Buffer,
    /// The rows that get the head, and their final mixed rows side by side.
    head_rows: Buffer,
    head_in: Buffer,
    shared_gate: Buffer,
    experts: Buffer,
    /// `experts` in half precision, for the half-precision expert kernels.
    experts_h: Buffer,
    moe: Buffer,
    shared_h: Buffer,
    shared_u: Buffer,
    /// The plan of the grouped expert kernels (kernels/model.metal, moe_count).
    plan: Buffer,
    /// The steps of the plan: the pairs of each expert in each slice of the route, where they
    /// start in the plan, and the rank of each pair in its slice.
    group_counts: Buffer,
    group_base: Buffer,
    group_ranks: Buffer,
    /// The tiles of `expert_stage_*`: their count, then each as its expert's place in the plan
    /// and its rank among the expert's tiles.
    group_tiles: Buffer,
    /// `[row][used][embd]`: each expert's weighted output, before their sum.
    parts: Buffer,
    shared: Buffer,
    emb: Buffer,
    ple_key: Buffer,
    ple_value: Buffer,
    logits: Buffer,
    tokens: Buffer,
    rows: Buffer,
    groups: Buffer,
    taps: Buffer,
    none: Buffer,
}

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

pub struct Engine<'a> {
    gpu: Gpu,
    gguf: &'a Gguf,
    pub config: Config,
    weights: Weights,
    slots: usize,
    context: usize,
    /// The tokens of each slot's stream so far.
    history: Vec<Vec<u32>>,
    /// The context passes the indexer's top_k tokens: QSA runs the indexer.
    indexer: bool,
    /// The index of each layer among the layers of its kind.
    kind_index: Vec<usize>,
    /// For each GDN layer: the offsets, in floats, of its `ssm_dt.bias` and `ssm_a` among
    /// the vectors on the GPU.
    gdn_vectors: Buffer,
    gdn_layers: usize,
    qsa_layers: usize,
    state: State,
    a: Activations,
    rope: Buffer,
    /// Layers after which the mean of the streams is kept.
    taps: Vec<usize>,
    /// Layers whose next layer's block input is kept for the draft.
    captures: Vec<usize>,
    /// The groups of the last cycle, when it verified a draft, and the length of each
    /// slot's history before it.
    verified: Option<Vec<(Group, usize)>>,
    /// The last `commit`, which the GPU may still run alongside the draft: `settle` waits
    /// for it before the CPU touches the state or the cycle buffers again.
    committing: RefCell<Option<Pending>>,
    /// When set, each dispatch runs in its own command buffer and its GPU time is added
    /// to its label: count and seconds.
    profile: RefCell<Option<BTreeMap<String, (usize, f64)>>>,
    /// Labels whose dispatches are left out, to measure what they cost (the results are
    /// then wrong).
    skipped: Vec<String>,
    /// The expert kernels take their inputs in half precision and multiply in it.
    half_experts: bool,
    /// The dense matrix-tile kernels decode their weights in half.
    half_dense: bool,
    /// Rows from which the half expert kernels of `STAGE_EXPERT_FORMATS` run on matrix
    /// tiles: `STAGE_ROWS_EXPERTS`, changed only to compare them on other cycles.
    tile_rows: usize,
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

fn floats(gpu: &Gpu, count: usize) -> Result<Buffer> {
    gpu.buffer(count * 4)
}

impl<'a> Engine<'a> {
    /// Loads the weights and allocates `slots` streams of `context` positions each.
    /// An engine of `slots` streams of `context` positions each. `taps`: layers whose stream
    /// mean `taps` returns; `captures`: layers whose next layer's block input `captures`
    /// returns, for the draft.
    pub fn new(gguf: &'a Gguf, slots: usize, context: usize, taps: Vec<usize>, captures: Vec<usize>, progress: impl FnMut(usize, usize)) -> Result<Self> {
        let config = Config::from_gguf(gguf)?;
        // Past the indexer's top_k tokens, QSA attends sparsely (kernels/model.metal, IDX_*).
        let indexer = context > config.attn.indexer_top_k;
        if indexer {
            let at = &config.attn;
            ensure!(
                at.indexer_heads == INDEX_HEADS && at.indexer_head == INDEX_DIM && at.pool == INDEX_BLOCK && at.indexer_top_k == INDEX_TOP * INDEX_BLOCK,
                "the indexer kernels are built for {INDEX_HEADS} heads of {INDEX_DIM} and {INDEX_TOP} blocks of {INDEX_BLOCK}"
            );
            ensure!(context.is_multiple_of(INDEX_BLOCK), "a context past {} positions is a multiple of {INDEX_BLOCK}", at.indexer_top_k);
        }
        let gpu = Gpu::new()?;
        for (kernel, threads) in [("gdn_step", GDN_THREADS), ("qsa_prep", 576), ("argmax", 1024)] {
            let max = gpu.pipeline(kernel)?.max_threads_per_group();
            ensure!(max >= threads, "{kernel} runs {threads} threads per group, the GPU allows {max}");
        }
        let weights = Weights::load(&gpu, gguf, config.layers, progress)?;
        let mut kind_index = Vec::with_capacity(config.layers);
        let (mut gdn_layers, mut qsa_layers) = (0, 0);
        for &recurrent in &config.recurrent {
            let counter = if recurrent { &mut gdn_layers } else { &mut qsa_layers };
            kind_index.push(*counter);
            *counter += 1;
        }
        let mut offsets = Vec::with_capacity(2 * gdn_layers);
        for il in (0..config.layers).filter(|&il| config.recurrent[il]) {
            for name in ["ssm_dt.bias", "ssm_a"] {
                offsets.push(u32::try_from(weights.vector(&format!("blk.{il}.{name}"))? / 4)?);
            }
        }
        let gdn_vectors = gpu.buffer_from(&offsets)?;
        let g = &config.gdn;
        let at = &config.attn;
        let width = config.streams * config.embd;
        let taps_per_row = taps.len().max(1);
        let state = State {
            conv: floats(&gpu, slots * gdn_layers * (g.conv_kernel - 1) * g.conv_dim())?,
            // In half: the recurrent rule runs in float, and the state is read and written once
            // per cycle.
            ssm: gpu.buffer(slots * gdn_layers * g.value_heads * g.head * g.head * 2)?,
            keys: gpu.buffer(slots * qsa_layers * context * at.kv_heads * at.head * 2)?,
            values: gpu.buffer(slots * qsa_layers * context * at.kv_heads * at.head * 2)?,
            index_keys: gpu.buffer(if indexer { slots * qsa_layers * context * INDEX_DIM * 2 } else { 16 })?,
            index_blocks: gpu.buffer(if indexer { slots * qsa_layers * context / INDEX_BLOCK * INDEX_DIM * 2 } else { 16 })?,
            ple: floats(&gpu, slots * (config.ple.conv_kernel - 1) * config.ple.ngram * width)?,
        };
        let r = MAX_ROWS;
        let e = config.embd;
        let gdn_rows = (gdn_layers * VERIFY_ROWS).max(MAX_ROWS);
        let a = Activations {
            res: floats(&gpu, r * width)?,
            xn: floats(&gpu, r * width)?,
            lo: floats(&gpu, r * (config.hc_rank + config.streams))?,
            act: floats(&gpu, r * config.hc_rank)?,
            gate: floats(&gpu, r * width)?,
            mixed: floats(&gpu, r * e)?,
            mixed_h: gpu.buffer(r * e * 2)?,
            out: floats(&gpu, r * e)?,
            qkvz: floats(&gpu, gdn_rows * (g.conv_dim() + g.value_dim()))?,
            ba: floats(&gpu, gdn_rows * 2 * g.value_heads)?,
            co: floats(&gpu, gdn_rows * g.conv_dim())?,
            ple_stash: floats(&gpu, r * width)?,
            captures: floats(&gpu, r * captures.len().max(1) * e)?,
            gdn_gd: floats(&gpu, r * 2 * g.value_heads)?,
            gdn_qk: floats(&gpu, r * g.key_heads)?,
            gdn_y: floats(&gpu, r * g.value_dim())?,
            qg: floats(&gpu, r * 2 * at.heads * at.head)?,
            kx: floats(&gpu, r * at.kv_heads * at.head)?,
            vx: floats(&gpu, r * at.kv_heads * at.head)?,
            queries: floats(&gpu, r * at.heads * at.head)?,
            attn: floats(&gpu, r * at.heads * at.head)?,
            attn_part: floats(&gpu, r * at.heads * ATT_CHUNKS * at.head)?,
            attn_ml: floats(&gpu, r * at.heads * ATT_CHUNKS * 2)?,
            index_qraw: floats(&gpu, if indexer { r * INDEX_HEADS * INDEX_DIM } else { 4 })?,
            index_kraw: floats(&gpu, if indexer { r * INDEX_DIM } else { 4 })?,
            index_q: gpu.buffer(if indexer { r * INDEX_HEADS * INDEX_DIM * 2 } else { 16 })?,
            index_scores: floats(&gpu, if indexer { r * context / INDEX_BLOCK } else { 4 })?,
            index_lists: gpu.buffer(if indexer { r * INDEX_TOP * 4 } else { 16 })?,
            router: floats(&gpu, r * config.moe.experts)?,
            route: floats(&gpu, config.layers * r * config.moe.used * 2)?,
            head_rows: gpu.buffer(VERIFY_ROWS * 4)?,
            head_in: floats(&gpu, VERIFY_ROWS * e)?,
            shared_gate: floats(&gpu, r)?,
            experts: floats(&gpu, r * config.moe.used * config.moe.ffn)?,
            experts_h: gpu.buffer(r * config.moe.used * config.moe.ffn * 2)?,
            moe: floats(&gpu, r * e)?,
            shared_h: floats(&gpu, r * config.moe.shared_ffn)?,
            shared_u: floats(&gpu, r * config.moe.shared_ffn)?,
            plan: floats(&gpu, 769 + r * config.moe.used)?,
            group_counts: floats(&gpu, (r * config.moe.used).div_ceil(GROUP_SLICE) * config.moe.experts)?,
            group_base: floats(&gpu, (r * config.moe.used).div_ceil(GROUP_SLICE) * config.moe.experts)?,
            group_ranks: floats(&gpu, r * config.moe.used)?,
            group_tiles: floats(&gpu, 1 + r * config.moe.used / TILE_PAIRS + config.moe.experts)?,
            parts: floats(&gpu, r * config.moe.used * e)?,
            shared: floats(&gpu, r * e)?,
            emb: floats(&gpu, r * e)?,
            ple_key: floats(&gpu, r * width)?,
            ple_value: floats(&gpu, r * e)?,
            logits: floats(&gpu, VERIFY_ROWS * config.vocab)?,
            tokens: floats(&gpu, VERIFY_ROWS)?,
            rows: gpu.buffer(r * size_of::<Row>())?,
            groups: gpu.buffer(r * size_of::<Group>())?,
            taps: floats(&gpu, r * taps_per_row * e)?,
            none: gpu.buffer(16)?,
        };
        let half = at.rope_dims / 2;
        let mut table = Vec::with_capacity(context * half * 2);
        for pos in 0..context {
            for i in 0..half {
                let theta = pos as f64 * at.rope_base.powf(-2.0 * i as f64 / at.rope_dims as f64);
                let (sin, cos) = theta.sin_cos();
                table.extend_from_slice(&[cos as f32, sin as f32]);
            }
        }
        let rope = gpu.buffer_from(&table)?;
        Ok(Self {
            gpu,
            gguf,
            config,
            weights,
            slots,
            context,
            history: vec![Vec::new(); slots],
            indexer,
            kind_index,
            gdn_vectors,
            gdn_layers,
            qsa_layers,
            state,
            a,
            rope,
            taps,
            captures,
            verified: None,
            committing: RefCell::new(None),
            profile: RefCell::new(None),
            skipped: Vec::new(),
            half_experts: false,
            half_dense: false,
            tile_rows: STAGE_ROWS_EXPERTS,
        })
    }

    /// Starts or stops the profile mode; stopping returns the GPU time per label.
    pub fn profile(&self, on: bool) -> Option<BTreeMap<String, (usize, f64)>> {
        self.profile.replace(on.then(BTreeMap::new))
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights.bytes()
    }

    /// The tokens of `slot`'s stream so far.
    pub fn history(&self, slot: usize) -> &[u32] {
        &self.history[slot]
    }

    /// Empties `slot` for a new stream. No cycle may be in flight.
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        self.settle()?;
        self.history[slot].clear();
        let g = &self.config.gdn;
        let conv = self.gdn_layers * (g.conv_kernel - 1) * g.conv_dim();
        self.state.conv.as_mut_slice::<f32>()[slot * conv..(slot + 1) * conv].fill(0.0);
        let ssm = self.gdn_layers * g.value_heads * g.head * g.head;
        self.state.ssm.as_mut_slice::<u16>()[slot * ssm..(slot + 1) * ssm].fill(0);
        let ple = (self.config.ple.conv_kernel - 1) * self.config.ple.ngram * self.config.streams * self.config.embd;
        self.state.ple.as_mut_slice::<f32>()[slot * ple..(slot + 1) * ple].fill(0.0);
        Ok(())
    }

    /// The sizes, in values, of a slot's convolution, GDN and PLE states.
    fn state_sizes(&self) -> (usize, usize, usize) {
        let g = &self.config.gdn;
        (
            self.gdn_layers * (g.conv_kernel - 1) * g.conv_dim(),
            self.gdn_layers * g.value_heads * g.head * g.head,
            (self.config.ple.conv_kernel - 1) * self.config.ple.ngram * self.config.streams * self.config.embd,
        )
    }

    /// The state at the end of `slot`'s history, and with `kv` the QSA keys and values of its
    /// positions: what `restore` needs to resume the stream there. No cycle may be in flight.
    pub fn snapshot(&self, slot: usize, kv: bool) -> Result<Snapshot> {
        self.settle()?;
        let (conv, ssm, ple) = self.state_sizes();
        let part = |buffer: &Buffer, n: usize| buffer.as_slice::<f32>()[slot * n..(slot + 1) * n].to_vec();
        let (mut keys, mut values, mut index_keys, mut index_blocks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if kv {
            let row = self.config.attn.kv_heads * self.config.attn.head;
            let positions = self.history[slot].len();
            let len = positions * row;
            for layer in 0..self.qsa_layers {
                let at = (slot * self.qsa_layers + layer) * self.context * row;
                keys.extend_from_slice(&self.state.keys.as_slice::<u16>()[at..at + len]);
                values.extend_from_slice(&self.state.values.as_slice::<u16>()[at..at + len]);
                if self.indexer {
                    let at = (slot * self.qsa_layers + layer) * self.context * INDEX_DIM;
                    index_keys.extend_from_slice(&self.state.index_keys.as_slice::<u16>()[at..at + positions * INDEX_DIM]);
                    let at = at / INDEX_BLOCK;
                    index_blocks.extend_from_slice(&self.state.index_blocks.as_slice::<u16>()[at..at + positions / INDEX_BLOCK * INDEX_DIM]);
                }
            }
        }
        Ok(Snapshot {
            tokens: self.history[slot].clone(),
            conv: part(&self.state.conv, conv),
            ssm: self.state.ssm.as_slice::<u16>()[slot * ssm..(slot + 1) * ssm].to_vec(),
            ple: part(&self.state.ple, ple),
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
        self.settle()?;
        let (conv, ssm, ple) = self.state_sizes();
        self.state.conv.as_mut_slice::<f32>()[slot * conv..(slot + 1) * conv].copy_from_slice(&snapshot.conv);
        self.state.ssm.as_mut_slice::<u16>()[slot * ssm..(slot + 1) * ssm].copy_from_slice(&snapshot.ssm);
        self.state.ple.as_mut_slice::<f32>()[slot * ple..(slot + 1) * ple].copy_from_slice(&snapshot.ple);
        if !snapshot.keys.is_empty() {
            let row = self.config.attn.kv_heads * self.config.attn.head;
            let positions = snapshot.tokens.len();
            let len = positions * row;
            for layer in 0..self.qsa_layers {
                let at = (slot * self.qsa_layers + layer) * self.context * row;
                let from = layer * len..(layer + 1) * len;
                self.state.keys.as_mut_slice::<u16>()[at..at + len].copy_from_slice(&snapshot.keys[from.clone()]);
                self.state.values.as_mut_slice::<u16>()[at..at + len].copy_from_slice(&snapshot.values[from]);
                if self.indexer {
                    let (len, at) = (positions * INDEX_DIM, (slot * self.qsa_layers + layer) * self.context * INDEX_DIM);
                    self.state.index_keys.as_mut_slice::<u16>()[at..at + len].copy_from_slice(&snapshot.index_keys[layer * len..(layer + 1) * len]);
                    let (len, at) = (positions / INDEX_BLOCK * INDEX_DIM, at / INDEX_BLOCK);
                    self.state.index_blocks.as_mut_slice::<u16>()[at..at + len].copy_from_slice(&snapshot.index_blocks[layer * len..(layer + 1) * len]);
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
        ensure!(self.indexer, "the indexer runs past {} positions", self.config.attn.indexer_top_k);
        let (dim, heads, layer) = (INDEX_DIM, INDEX_HEADS, self.qsa_layers - 1);
        let il = (0..self.config.layers).filter(|&il| !self.config.recurrent[il]).last().context("a QSA layer")?;
        let vectors = self.weights.vectors.as_slice::<f32>();
        let vector = |name: &str| -> Result<&[f32]> {
            let at = self.weights.vector(&format!("blk.{il}.indexer.{name}.weight"))? / 4;
            Ok(&vectors[at..at + dim])
        };
        let (q_norm, k_norm) = (vector("q_norm")?, vector("k_norm")?);
        let rope = self.rope.as_slice::<f32>();
        let bf = |x: f32| half::bf16::from_f32(x).to_bits();
        let widen = |h: u16| half::bf16::from_bits(h).to_f32();
        // RMS norm, scale and rotation of one head at `pos`, as the kernels do it.
        let prepare = |v: &mut [f32], norm: &[f32], pos: usize| {
            let inv = 1.0 / ((v.iter().map(|x| x * x).sum::<f32>() / dim as f32 + self.config.eps).sqrt());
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
        let qraw = self.a.index_qraw.as_slice::<f32>();
        let gpu_q = self.a.index_q.as_slice::<u16>();
        let infos = self.a.rows.as_slice::<Row>();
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
        let keys = &self.state.index_keys.as_slice::<u16>()[(slot * self.qsa_layers + layer) * self.context * dim..];
        let blocks = &self.state.index_blocks.as_slice::<u16>()[(slot * self.qsa_layers + layer) * self.context / INDEX_BLOCK * dim..];
        for b in 0..positions / INDEX_BLOCK {
            let mut v: Vec<f32> =
                (0..dim).map(|d| (0..INDEX_BLOCK).map(|j| widen(keys[(b * INDEX_BLOCK + j) * dim + d])).fold(0.0, |s, k| s + k) / INDEX_BLOCK as f32).collect();
            prepare(&mut v, k_norm, b * INDEX_BLOCK);
            for (d, &x) in v.iter().enumerate() {
                check.block_values += 1;
                check.block_ulps += usize::from(blocks[b * dim + d] != bf(x));
                check.block_far += usize::from(!near(blocks[b * dim + d], bf(x)));
            }
        }
        let scores = self.a.index_scores.as_slice::<f32>();
        let lists = self.a.index_lists.as_slice::<u32>();
        let width = self.context / INDEX_BLOCK;
        for &t in rows {
            let complete = (infos[t].pos as usize + 1) / INDEX_BLOCK;
            if complete <= INDEX_TOP {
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
            let mut top: Vec<u32> = order[..INDEX_TOP].iter().map(|&b| b as u32).collect();
            top.sort_unstable();
            check.list_differences += usize::from(top != lists[t * INDEX_TOP..(t + 1) * INDEX_TOP]);
        }
        // The gated attention output of every 8th row: over the positions of its list and its
        // tail past INDEX_TOP complete blocks, else over every position up to its own.
        let at = &self.config.attn;
        let (q_heads, head, kv_width) = (at.heads, at.head, at.kv_heads * at.head);
        let queries = self.a.queries.as_slice::<f32>();
        let qg = self.a.qg.as_slice::<f32>();
        let attn = self.a.attn.as_slice::<f32>();
        let cache = (slot * self.qsa_layers + layer) * self.context * kv_width;
        let half = |h: &u16| half::f16::from_bits(*h).to_f32();
        let kc: Vec<f32> = self.state.keys.as_slice::<u16>()[cache..cache + positions * kv_width].iter().map(half).collect();
        let vc: Vec<f32> = self.state.values.as_slice::<u16>()[cache..cache + positions * kv_width].iter().map(half).collect();
        for &t in rows.iter().step_by(8) {
            let pos = infos[t].pos as usize;
            let complete = (pos + 1) / INDEX_BLOCK;
            let positions: Vec<usize> = if complete <= INDEX_TOP {
                (0..=pos).collect()
            } else {
                let list = &lists[t * INDEX_TOP..(t + 1) * INDEX_TOP];
                list.iter().flat_map(|&b| b as usize * INDEX_BLOCK..(b as usize + 1) * INDEX_BLOCK).chain(complete * INDEX_BLOCK..=pos).collect()
            };
            for h in 0..q_heads {
                let q = &queries[(t * q_heads + h) * head..(t * q_heads + h + 1) * head];
                let kv = (h / (q_heads / at.kv_heads)) * head;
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
        let e = self.config.embd;
        &self.a.mixed.as_slice::<f32>()[t * e..(t + 1) * e]
    }

    /// The logits of row `t` of the last cycle.
    pub fn logits(&self, t: usize) -> &[f32] {
        let v = self.config.vocab;
        &self.a.logits.as_slice::<f32>()[t * v..(t + 1) * v]
    }

    /// The draft's inputs of the last cycle: `[row][capture][embd]`.
    pub fn captures(&self) -> &Buffer {
        &self.a.captures
    }

    /// The experts chosen for row `t` of the last cycle at layer `il`.
    pub fn routes(&self, il: usize, t: usize) -> Vec<u32> {
        let used = self.config.moe.used;
        let all = self.a.route.as_slice::<u32>();
        let at = (il * MAX_ROWS + t) * used * 2;
        all[at..at + 2 * used].iter().step_by(2).copied().collect()
    }

    /// The taps of row `t` of the last cycle: `[tap][embd]`.
    pub fn taps(&self, t: usize) -> &[f32] {
        let n = self.taps.len().max(1) * self.config.embd;
        &self.a.taps.as_slice::<f32>()[t * n..(t + 1) * n]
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
        crate::legacy::gpu::recorder::record(|| {
            let slots: Vec<serde_json::Value> = rows
                .chunk_by(|a, b| a.0 == b.0)
                .map(|run| {
                    let tokens: Vec<u32> = run.iter().map(|&(_, token)| token).collect();
                    serde_json::json!({"pos": self.history.get(run[0].0).map_or(0, Vec::len), "slot": run[0].0, "tokens": tokens})
                })
                .collect();
            let heads = if heads == Heads::Every { "every" } else { "last" };
            serde_json::json!({"event": "cycle", "heads": heads, "slots": slots, "verify": verify})
        });
        self.settle()?;
        let lengths: Vec<usize> = (0..self.slots).map(|slot| self.history[slot].len()).collect();
        let mut groups: Vec<Group> = Vec::new();
        let mut infos = Vec::with_capacity(rows.len());
        for (t, &(slot, token)) in rows.iter().enumerate() {
            ensure!(slot < self.slots, "no slot {slot}");
            match groups.last_mut() {
                Some(g) if g.slot == slot as u32 => g.count += 1,
                _ => {
                    ensure!(!groups.iter().any(|g| g.slot == slot as u32), "the rows of a stream must be consecutive");
                    groups.push(Group { slot: slot as u32, first: t as u32, count: 1, unused: 0 });
                }
            }
            let pos = self.history[slot].len();
            ensure!(pos < self.context, "slot {slot} is full ({} positions)", self.context);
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
        // The most complete blocks of a row: past INDEX_TOP, the row attends sparsely.
        let blocks = infos.iter().map(|r| (r.pos as usize + 1) / INDEX_BLOCK).max().unwrap_or(0);
        let mut cmd = self.commands()?;
        for il in 0..self.config.layers {
            if matches!(il, 1 | 4 | 10 | 20) {
                // The GPU starts on the first layers while the next ones are encoded.
                cmd.send()?;
            }
            if il == self.config.ple.layer {
                self.ple(&mut cmd, il, n, groups.len(), verify)?;
            }
            let p = format!("blk.{il}.");
            let attn_down = format!("{p}hc_attn_down_inject.weight");
            self.hc_mix(&mut cmd, &format!("{p}hc_attn_norm.weight"), &attn_down, &format!("{p}hc_attn_up.weight"), n)?;
            if let Some(k) = self.captures.iter().position(|&id| id + 1 == il) {
                let step = Step { width: self.captures.len() as u32, layer: k as u32, ..Step::default() };
                self.dispatch(
                    &mut cmd,
                    "capture",
                    &[(&self.a.mixed).into(), (&self.a.captures).into()],
                    step,
                    Launch { groups: [self.config.embd / 256, n, 1], threads: [256, 1, 1], shared: 0 },
                )?;
            }
            if self.config.recurrent[il] {
                self.gdn(&mut cmd, il, n, groups.len(), verify)?;
            } else {
                self.qsa(&mut cmd, il, n, blocks)?;
            }
            self.combine(&mut cmd, &attn_down, false, n)?;
            let ffn_down = format!("{p}hc_ffn_down_inject.weight");
            self.hc_mix(&mut cmd, &format!("{p}hc_ffn_norm.weight"), &ffn_down, &format!("{p}hc_ffn_up.weight"), n)?;
            self.ffn(&mut cmd, il, n)?;
            self.combine(&mut cmd, &ffn_down, true, n)?;
            if let Some(k) = self.taps.iter().position(|&l| l == il) {
                let step = Step { width: self.taps.len() as u32, layer: k as u32, ..Step::default() };
                self.dispatch(
                    &mut cmd,
                    "hc_tap",
                    &[(&self.a.res).into(), (&self.a.taps).into()],
                    step,
                    Launch { groups: [self.config.embd / 256, n, 1], threads: [256, 1, 1], shared: 0 },
                )?;
            }
        }
        self.hc_mix(&mut cmd, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", n)?;
        let headed = match heads {
            Heads::Every => {
                self.linear(&mut cmd, "output.weight", &self.a.mixed, &self.a.logits, n)?;
                n
            }
            Heads::Last => {
                let last: Vec<u32> = groups.iter().map(|g| g.first + g.count - 1).collect();
                self.a.head_rows.as_mut_slice::<u32>()[..last.len()].copy_from_slice(&last);
                let binds = [(&self.a.mixed).into(), (&self.a.head_in).into(), (&self.a.head_rows).into()];
                let launch = Launch { groups: [self.config.embd / 256, last.len(), 1], threads: [256, 1, 1], shared: 0 };
                self.dispatch(&mut cmd, "gather_rows", &binds, Step::default(), launch)?;
                self.linear(&mut cmd, "output.weight", &self.a.head_in, &self.a.logits, last.len())?;
                last.len()
            }
        };
        let step = Step { width: self.config.vocab as u32, ..Step::default() };
        self.dispatch(&mut cmd, "argmax", &[(&self.a.logits).into(), (&self.a.tokens).into()], step, Launch::linear(headed, 1024))?;
        let encode = begun.elapsed().as_secs_f64() - inputs;
        let timing = self.finish(cmd)?;
        crate::legacy::gpu::recorder::record(|| serde_json::json!({"event": "cycle_end", "tokens": &self.a.tokens.as_slice::<u32>()[..headed]}));
        let wait = begun.elapsed().as_secs_f64() - inputs - encode;
        let time = CycleTime { inputs, encode, wait, gpu: timing.seconds() };
        Ok((time, self.a.tokens.as_slice::<u32>()[..headed].to_vec()))
    }

    /// Writes the CPU-side inputs: the embedding of each row into its streams, the PLE table
    /// rows of each row, and the row and group descriptions. The scattered table rows are
    /// first all asked for, so that their reads from the disk overlap.
    fn inputs(&mut self, rows: &[(usize, u32)], infos: &[Row], groups: &[Group]) -> Result<()> {
        let (e, streams) = (self.config.embd, self.config.streams);
        let embd = self.gguf.tensor("token_embd.weight")?;
        let table = self.gguf.tensor("per_layer_token_embd.weight")?;
        let ple: Vec<Vec<usize>> = infos.iter().map(|info| ple_rows(&self.config.ple, &self.history[info.slot as usize], info.pos as usize)).collect();
        for (&(_, token), table_rows) in rows.iter().zip(&ple) {
            self.ask_rows(token, table_rows)?;
        }
        let res = self.a.res.as_mut_slice::<f32>();
        let mut row = vec![0f32; e];
        for (t, &(_, token)) in rows.iter().enumerate() {
            dequantize(embd.ty, self.gguf.row_bytes(embd, token as usize, 1), &mut row);
            for s in 0..streams {
                res[(t * streams + s) * e..][..e].copy_from_slice(&row);
            }
        }
        let head = self.config.ple.head;
        let emb = self.a.emb.as_mut_slice::<f32>();
        for (t, table_rows) in ple.iter().enumerate() {
            for (h, &table_row) in table_rows.iter().enumerate() {
                dequantize(table.ty, self.gguf.row_bytes(table, table_row, 1), &mut emb[t * e + h * head..][..head]);
            }
        }
        self.a.rows.as_mut_slice::<Row>()[..infos.len()].copy_from_slice(infos);
        self.a.groups.as_mut_slice::<Group>()[..groups.len()].copy_from_slice(groups);
        Ok(())
    }

    /// Asks the system to start reading the embedding row of `token` and the PLE table rows
    /// `table_rows` into memory, without waiting.
    fn ask_rows(&self, token: u32, table_rows: &[usize]) -> Result<()> {
        self.gguf.prefetch_rows(self.gguf.tensor("token_embd.weight")?, token as usize, 1);
        let table = self.gguf.tensor("per_layer_token_embd.weight")?;
        for &row in table_rows {
            self.gguf.prefetch_rows(table, row, 1);
        }
        Ok(())
    }

    /// Asks the system to start reading the table rows of `tokens[positions]`, which a later
    /// cycle of the stream of `tokens` will read: the 16 PLE rows of a token lie anywhere in a
    /// table of 11.5 GB, and come from the disk unless the system keeps them. Sent while the
    /// GPU runs the cycle before, the reads overlap with it.
    pub fn prefetch(&self, tokens: &[u32], positions: std::ops::Range<usize>) -> Result<()> {
        for pos in positions {
            self.ask_rows(tokens[pos], &ple_rows(&self.config.ple, tokens, pos))?;
        }
        Ok(())
    }

    pub(crate) fn dispatch<P: Pod>(&self, cmd: &mut Commands, kernel: &str, binds: &[Bind<'_>], params: P, launch: Launch) -> Result<()> {
        self.labelled(cmd, kernel, kernel, binds, params, launch)
    }

    /// Runs the expert kernels in half precision (inputs and products, sums in float): faster,
    /// with relative errors near 1e-3 on the expert outputs. Off by default: exact.
    pub fn set_half_experts(&mut self, on: bool) {
        self.half_experts = on;
    }

    /// Runs the half expert kernels on matrix tiles from `rows` rows per cycle.
    pub fn set_tile_rows(&mut self, rows: usize) {
        self.tile_rows = rows;
    }

    pub fn half_experts(&self) -> bool {
        self.half_experts
    }

    /// Decodes the weights of the dense matrix-tile kernels in half where a kernel exists
    /// (scales rounded to half: relative errors near 1e-3 on the outputs). Off by default.
    pub fn set_half_dense(&mut self, on: bool) {
        self.half_dense = on;
    }

    pub fn half_dense(&self) -> bool {
        self.half_dense
    }

    /// Leaves out the dispatches whose label contains one of `labels`: a measure of their
    /// cost, the results being wrong.
    pub fn skip(&mut self, labels: Vec<String>) {
        self.skipped = labels;
    }

    fn labelled<P: Pod>(&self, cmd: &mut Commands, label: &str, kernel: &str, binds: &[Bind<'_>], params: P, launch: Launch) -> Result<()> {
        if self.skipped.iter().any(|s| label.contains(s.as_str())) {
            cmd.skip();
            return Ok(());
        }
        let pipeline = self.gpu.pipeline(kernel)?;
        let threads: usize = launch.threads.iter().product();
        ensure!(threads <= pipeline.max_threads_per_group(), "{kernel}: {threads} threads per group, at most {}", pipeline.max_threads_per_group());
        cmd.label(label);
        cmd.dispatch(&pipeline, binds, Some(&params), launch);
        Ok(())
    }

    /// A command buffer, timed dispatch by dispatch in profile mode.
    pub(crate) fn commands(&self) -> Result<Commands> {
        match self.profile.borrow().is_some() {
            true => self.gpu.timed_commands(PROFILED_DISPATCHES),
            false => self.gpu.commands(),
        }
    }

    /// Waits for the GPU to finish the last `commit`.
    fn settle(&self) -> Result<()> {
        match self.committing.borrow_mut().take() {
            Some(pending) => pending.wait().map(|_| ()),
            None => Ok(()),
        }
    }

    /// Runs `cmd` and waits for it; in profile mode, adds its dispatches to the profile.
    pub(crate) fn finish(&self, cmd: Commands) -> Result<GpuTiming> {
        let timing = cmd.commit().wait()?;
        if let Some(profile) = self.profile.borrow_mut().as_mut() {
            for (label, seconds) in &timing.dispatches {
                let entry = profile.entry(label.clone()).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += seconds;
            }
        }
        Ok(timing)
    }

    fn vector(&self, name: &str) -> Result<Bind<'_>> {
        Ok(self.weights.vectors.at(self.weights.vector(name)?))
    }

    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub(crate) fn gguf(&self) -> &Gguf {
        self.gguf
    }

    fn codes(&self, m: &Matrix) -> (Bind<'_>, Bind<'_>) {
        (self.weights.codes.at(m.codes), self.weights.meta.at(m.meta))
    }

    /// The token embedding row of `token`, in f32.
    pub(crate) fn embedding(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let embd = self.gguf.tensor("token_embd.weight")?;
        dequantize(embd.ty, self.gguf.row_bytes(embd, token as usize, 1), out);
        Ok(())
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` the trunk's or the head's matrix `name`.
    fn linear<'b>(&self, cmd: &mut Commands, name: &str, x: impl Into<Bind<'b>>, y: impl Into<Bind<'b>>, n: usize) -> Result<()> {
        self.linear_with(cmd, &self.weights, name, x, y, n)
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` the matrix `name` of `weights`: above 4
    /// rows, on matrix tiles when the format has them, else by column kernels of up to 8 rows.
    pub(crate) fn linear_with<'b>(
        &self,
        cmd: &mut Commands,
        weights: &Weights,
        name: &str,
        x: impl Into<Bind<'b>>,
        y: impl Into<Bind<'b>>,
        n: usize,
    ) -> Result<()> {
        let (x, y): (Bind<'_>, Bind<'_>) = (x.into(), y.into());
        let m = weights.matrix(name)?;
        let groups = m.out_pad / 32;
        let blocks = m.in_dim / 256;
        let (codes, meta) = (weights.codes.at(m.codes), weights.meta.at(m.meta));
        let params = |rows: usize| ColumnParams {
            in_dim: m.in_dim as u32,
            out_dim: m.out_dim as u32,
            rows: rows as u32,
            in_stride: m.in_dim as u32,
            out_stride: m.out_dim as u32,
            expert_words: 0,
            expert_meta: 0,
            used: 1,
        };
        // Rows `first..first + count`, by groups of up to 8 rows of the column kernel.
        let columns = |cmd: &mut Commands, first: usize, count: usize| -> Result<()> {
            let mut done = 0;
            while done < count {
                let part = (count - done).min(8);
                let r = part.next_power_of_two();
                let kernel = format!("column_{}_r{r}", m.kernel);
                let most = self.gpu.pipeline(&kernel)?.max_threads_per_group() / 32;
                let sgs = (512 / groups).clamp(4, 32).min(blocks).min(16384 / (r * 128)).min(most).max(1);
                let launch = Launch { groups: [groups, 1, 1], threads: [32 * sgs, 1, 1], shared: sgs * r * 32 * 4 };
                let label = format!("{} {kernel}", kind(name));
                let at = first + done;
                let (xs, ys) = (x.at(at * m.in_dim * 4), y.at(at * m.out_dim * 4));
                self.labelled(cmd, &label, &kernel, &[codes, meta, xs, ys, (&self.a.none).into()], params(part), launch)?;
                done += part;
            }
            Ok(())
        };
        // Rows `first..first + count` with the matrix-tile kernel: tiles of 8 rows, 1 or 2 per
        // threadgroup (3 or 4 spill registers and run 3 times slower).
        let half = self.half_dense && HALF_TILE_FORMATS.contains(&m.kernel);
        // Many rows: tiles of 64 rows by 64 columns. Narrow outputs or long inputs leave too few
        // tiles to fill the GPU (`hc_*_down_inject`: 260 outputs of 8192 inputs;
        // `ssm_beta_alpha`: 64 outputs), and they keep the register tiles.
        if half && stage_rows(n, m.out_dim) && m.out_dim >= 256 && m.in_dim <= 4096 {
            let kernel = format!("column_stage_{}", m.kernel);
            let label = format!("{} {kernel}", kind(name));
            let launch = Launch { groups: [n.div_ceil(64), groups.div_ceil(2), 1], threads: [128, 1, 1], shared: 0 };
            return self.labelled(cmd, &label, &kernel, &[codes, meta, x, y, (&self.a.none).into()], params(n), launch);
        }
        let tiles = |cmd: &mut Commands, first: usize, count: usize| -> Result<()> {
            let tiles = if count <= 8 { 1 } else { 2 };
            let sgs = if groups < 128 { 8 } else { 4 }.min(blocks);
            let shared = if sgs > 1 { sgs * tiles * 4 * 64 * 4 } else { 0 };
            let launch = Launch { groups: [count.div_ceil(8 * tiles), groups, 1], threads: [32 * sgs, 1, 1], shared };
            let kernel = format!("column_frag_{}_rb{tiles}{}", m.kernel, if half { "_h" } else { "" });
            let label = format!("{} {kernel}", kind(name));
            let (xs, ys) = (x.at(first * m.in_dim * 4), y.at(first * m.out_dim * 4));
            self.labelled(cmd, &label, &kernel, &[codes, meta, xs, ys, (&self.a.none).into()], params(count), launch)
        };
        // The half kernel beats the column kernel from 3 rows, the float one from 5.
        if n > if half { 2 } else { 4 } && TILE_FORMATS.contains(&m.kernel) {
            // A tile costs the same for 1 row as for 8, a group of two tiles the same for 9
            // rows as for 16: beyond 16 rows, a remainder of 8 rows or fewer runs in its own
            // dispatch beside the groups (one tile, or the column kernel up to 4 rows).
            let rest = if n > 16 && n % 16 <= 8 { n % 16 } else { 0 };
            tiles(cmd, 0, n - rest)?;
            if rest > 0 {
                cmd.overlap();
                if rest > 4 { tiles(cmd, n - rest, rest)? } else { columns(cmd, n - rest, rest)? }
            }
            return Ok(());
        }
        columns(cmd, 0, n)
    }

    /// The hyper-connection mixer: the block input `mixed` and, in `lo`, the inject weights.
    fn hc_mix(&self, cmd: &mut Commands, norm: &str, down: &str, up: &str, n: usize) -> Result<()> {
        let a = &self.a;
        let c = &self.config;
        let step = Step { eps: c.eps, ..Step::default() };
        self.dispatch(
            cmd,
            "hc_norm",
            &[(&a.res).into(), self.vector(norm)?, (&a.xn).into()],
            step,
            Launch { groups: [c.streams, n, 1], threads: [256, 1, 1], shared: 0 },
        )?;
        self.linear(cmd, down, &a.xn, &a.lo, n)?;
        let d = self.weights.matrix(down)?;
        let scale = 1.0 / c.streams as f32;
        let step = Step { width: d.out_dim as u32, rank: c.hc_rank as u32, scale, ..Step::default() };
        self.dispatch(cmd, "hc_act", &[(&a.lo).into(), (&a.act).into()], step, Launch::linear(n, c.hc_rank))?;
        self.linear(cmd, up, &a.act, &a.gate, n)?;
        let binds = [(&a.xn).into(), (&a.gate).into(), (&a.mixed).into(), (&a.mixed_h).into()];
        self.dispatch(cmd, "hc_mix", &binds, step, Launch { groups: [c.embd / 256, n, 1], threads: [256, 1, 1], shared: 0 })
    }

    /// Adds the block output to the streams, with the inject weights of the mixer `down`.
    fn combine(&self, cmd: &mut Commands, down: &str, ffn: bool, n: usize) -> Result<()> {
        let a = &self.a;
        let c = &self.config;
        let d = self.weights.matrix(down)?;
        let step = Step { width: d.out_dim as u32, rank: c.hc_rank as u32, scale: 1.0 / c.streams as f32, ..Step::default() };
        let (kernel, out) = if ffn { ("hc_combine_shared", &a.moe) } else { ("hc_combine", &a.out) };
        let binds = [(&a.res).into(), out.into(), (&a.lo).into(), (&a.shared).into(), (&a.shared_gate).into()];
        self.dispatch(cmd, kernel, &binds, step, Launch { groups: [c.embd / 256, n, 1], threads: [256, 1, 1], shared: 0 })
    }

    /// The byte offsets of GDN layer `k`'s rows in `qkvz`, `ba` and `co`.
    /// Byte offsets of GDN layer `k`'s rows in `qkvz`, `ba` and `co`: its own place in a
    /// verify cycle, the shared one otherwise.
    fn gdn_rows(&self, k: usize, verify: u32) -> (usize, usize, usize) {
        let g = &self.config.gdn;
        let rows = k * VERIFY_ROWS * 4 * verify as usize;
        (rows * (g.conv_dim() + g.value_dim()), rows * 2 * g.value_heads, rows * g.conv_dim())
    }

    fn gdn(&self, cmd: &mut Commands, il: usize, n: usize, groups: usize, verify: u32) -> Result<()> {
        let a = &self.a;
        let p = format!("blk.{il}.");
        let k = self.kind_index[il];
        let (at_qkvz, at_ba, at_co) = self.gdn_rows(k, verify);
        let (qkvz, ba, co) = (a.qkvz.at(at_qkvz), a.ba.at(at_ba), a.co.at(at_co));
        self.linear(cmd, &format!("{p}attn_qkv_gate.weight"), &a.mixed, qkvz, n)?;
        cmd.overlap();
        self.linear(cmd, &format!("{p}ssm_beta_alpha.weight"), &a.mixed, ba, n)?;
        let g = &self.config.gdn;
        let step =
            Step { layer: k as u32, layers: self.gdn_layers as u32, eps: self.config.eps, scale: 1.0 / (g.head as f32).sqrt(), verify, ..Step::default() };
        let binds = [qkvz, self.vector(&format!("{p}ssm_conv1d.weight"))?, (&self.state.conv).into(), co, (&a.groups).into()];
        self.dispatch(cmd, "gdn_conv", &binds, step, Launch { groups: [g.conv_dim() / 256, groups, 1], threads: [256, 1, 1], shared: 0 })?;
        let (gd, qk) = ((&a.gdn_gd).into(), (&a.gdn_qk).into());
        let binds = [co, ba, self.vector(&format!("{p}ssm_dt.bias"))?, self.vector(&format!("{p}ssm_a"))?, gd, qk];
        self.dispatch(cmd, "gdn_prep", &binds, step, Launch::linear(n, 32 * g.key_heads))?;
        let binds = [co, gd, qk, (&self.state.ssm).into(), (&a.gdn_y).into(), (&a.groups).into()];
        self.dispatch(cmd, "gdn_step", &binds, step, Launch { groups: [g.value_heads, groups, 1], threads: [GDN_THREADS, 1, 1], shared: 0 })?;
        let binds = [qkvz, self.vector(&format!("{p}ssm_norm.weight"))?, (&a.gdn_y).into()];
        self.dispatch(cmd, "gdn_gate", &binds, step, Launch { groups: [n, g.value_heads, 1], threads: [32, 1, 1], shared: 0 })?;
        self.linear(cmd, &format!("{p}ssm_out.weight"), &a.gdn_y, &a.out, n)
    }

    /// Keeps the first `count` rows of each slot `(slot, count)` of the last cycle, which
    /// verified a draft: the recurrent states move past them and the slot's stream ends
    /// after them. A slot of that cycle left out keeps none of its rows.
    pub fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<()> {
        let verified = self.verified.take().context("the last cycle verified no draft")?;
        self.settle()?;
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
        self.a.groups.as_mut_slice::<Group>()[..groups.len()].copy_from_slice(&groups);
        let (a, c) = (&self.a, &self.config);
        let g = &c.gdn;
        // A profile times each dispatch on the main queue.
        let side = groups.len() >= SIDE_COMMIT_SLOTS && self.profile.borrow().is_none();
        let mut cmd = if side { self.gpu.side_commands()? } else { self.commands()? };
        let step = Step { width: VERIFY_ROWS as u32, layers: self.gdn_layers as u32, eps: c.eps, ..Step::default() };
        let binds = [(&a.qkvz).into(), (&self.state.conv).into(), (&a.groups).into()];
        self.dispatch(
            &mut cmd,
            "gdn_conv_commit",
            &binds,
            step,
            Launch { groups: [g.conv_dim() / 256, groups.len(), self.gdn_layers], threads: [256, 1, 1], shared: 0 },
        )?;
        let binds = [(&a.co).into(), (&a.ba).into(), (&self.weights.vectors).into(), (&self.gdn_vectors).into(), (&self.state.ssm).into(), (&a.groups).into()];
        let launch = Launch { groups: [g.value_heads, groups.len(), self.gdn_layers], threads: [GDN_THREADS, 1, 1], shared: 0 };
        self.dispatch(&mut cmd, "gdn_replay", &binds, step, launch)?;
        let binds = [(&self.state.ple).into(), (&a.ple_stash).into(), (&a.groups).into()];
        let width = c.streams * c.embd;
        self.dispatch(&mut cmd, "ple_commit", &binds, Step::default(), Launch { groups: [width / 256, groups.len(), 1], threads: [256, 1, 1], shared: 0 })?;
        // The next use of the state waits for the replay: on the side queue, the GPU runs it
        // while the draft ingests the rows and proposes the next blocks. A profile waits.
        if self.profile.borrow().is_some() {
            self.finish(cmd)?;
        } else {
            *self.committing.borrow_mut() = Some(cmd.commit());
        }
        Ok(())
    }

    /// A QSA layer on `n` rows, whose rows have at most `blocks` complete blocks.
    fn qsa(&self, cmd: &mut Commands, il: usize, n: usize, blocks: usize) -> Result<()> {
        let a = &self.a;
        let p = format!("blk.{il}.");
        self.linear(cmd, &format!("{p}attn_q.weight"), &a.mixed, &a.qg, n)?;
        cmd.overlap();
        self.linear(cmd, &format!("{p}attn_k.weight"), &a.mixed, &a.kx, n)?;
        cmd.overlap();
        self.linear(cmd, &format!("{p}attn_v.weight"), &a.mixed, &a.vx, n)?;
        if self.indexer {
            cmd.overlap();
            self.linear(cmd, &format!("{p}indexer.q_proj.weight"), &a.mixed, &a.index_qraw, n)?;
            cmd.overlap();
            self.linear(cmd, &format!("{p}indexer.k_proj.weight"), &a.mixed, &a.index_kraw, n)?;
        }
        let at = &self.config.attn;
        let step = Step {
            layer: self.kind_index[il] as u32,
            layers: self.qsa_layers as u32,
            context: self.context as u32,
            eps: self.config.eps,
            scale: 1.0 / (at.head as f32).sqrt(),
            ..Step::default()
        };
        let binds = [
            (&a.qg).into(),
            (&a.kx).into(),
            (&a.vx).into(),
            self.vector(&format!("{p}attn_q_norm.weight"))?,
            self.vector(&format!("{p}attn_k_norm.weight"))?,
            (&self.rope).into(),
            (&a.queries).into(),
            (&self.state.keys).into(),
            (&self.state.values).into(),
            (&a.rows).into(),
        ];
        self.dispatch(cmd, "qsa_prep", &binds, step, Launch::linear(n, 32 * (at.heads + at.kv_heads)))?;
        if self.indexer {
            let binds = [
                (&a.index_qraw).into(),
                (&a.index_kraw).into(),
                self.vector(&format!("{p}indexer.q_norm.weight"))?,
                (&self.rope).into(),
                (&a.index_q).into(),
                (&self.state.index_keys).into(),
                (&a.rows).into(),
            ];
            self.dispatch(cmd, "qsa_index_prep", &binds, step, Launch::linear(n, 32 * (INDEX_HEADS + 1)))?;
            let binds = [
                (&self.state.index_keys).into(),
                self.vector(&format!("{p}indexer.k_norm.weight"))?,
                (&self.rope).into(),
                (&self.state.index_blocks).into(),
                (&a.rows).into(),
            ];
            self.dispatch(cmd, "qsa_index_pool", &binds, step, Launch::linear(n, 32))?;
            if blocks > INDEX_TOP {
                let binds = [(&a.index_q).into(), (&self.state.index_blocks).into(), (&a.index_scores).into(), (&a.rows).into()];
                let launch = Launch { groups: [blocks.div_ceil(128), n, 1], threads: [128, 1, 1], shared: 0 };
                self.dispatch(cmd, "qsa_index_score", &binds, step, launch)?;
                let binds = [(&a.index_scores).into(), (&a.index_lists).into(), (&a.rows).into()];
                self.dispatch(cmd, "qsa_index_select", &binds, step, Launch::linear(n, 256))?;
            }
        }
        // The positions of the longest row, in chunks of whole steps: no more chunks than it
        // has steps, nor than ATT_SIMD_GROUPS asks. A single chunk writes the attention itself.
        let positions = (blocks * INDEX_BLOCK + INDEX_BLOCK).min(INDEX_TOP * INDEX_BLOCK + INDEX_BLOCK - 1);
        let chunks = positions.div_ceil(ATT_STEP).min(ATT_CHUNKS).min(ATT_SIMD_GROUPS.div_ceil(at.kv_heads * n));
        let step = Step { width: chunks as u32, ..step };
        let binds = [
            (&a.queries).into(),
            (&self.state.keys).into(),
            (&self.state.values).into(),
            (&a.attn_part).into(),
            (&a.attn_ml).into(),
            (&a.rows).into(),
            (&a.index_lists).into(),
            (&a.qg).into(),
            (&a.attn).into(),
        ];
        self.dispatch(cmd, "qsa_attend", &binds, step, Launch { groups: [at.kv_heads, n, chunks], threads: [32, 1, 1], shared: 0 })?;
        if chunks > 1 {
            let binds = [(&a.attn_part).into(), (&a.attn_ml).into(), (&a.qg).into(), (&a.attn).into()];
            self.dispatch(cmd, "qsa_combine", &binds, step, Launch { groups: [at.heads, n, 1], threads: [32, 1, 1], shared: 0 })?;
        }
        self.linear(cmd, &format!("{p}attn_output.weight"), &a.attn, &a.out, n)
    }

    fn ffn(&self, cmd: &mut Commands, il: usize, n: usize) -> Result<()> {
        let a = &self.a;
        let p = format!("blk.{il}.");
        let used = self.config.moe.used;
        self.linear(cmd, &format!("{p}ffn_gate_inp.weight"), &a.mixed, &a.router, n)?;
        // The shared expert depends on `mixed` alone: it runs alongside the routed experts.
        let activate = self.shared_gate_up(cmd, &p, n)?;
        // Each layer keeps its routes for the cycle: `routes` reads them afterwards.
        let route = a.route.at(il * MAX_ROWS * used * 2 * 4);
        let binds = [(&a.router).into(), (&a.mixed).into(), self.vector(&format!("{p}ffn_gate_inp_shexp.weight"))?, route, (&a.shared_gate).into()];
        self.dispatch(cmd, "moe_route", &binds, Step::default(), Launch::linear(n, 256))?;
        if let Some(total) = activate {
            cmd.overlap();
            let step = Step { width: total as u32, ..Step::default() };
            self.dispatch(cmd, "silu_mul", &[(&a.shared_h).into(), (&a.shared_u).into()], step, Launch::linear(total.div_ceil(256), 256))?;
        }

        let gate = self.weights.matrix(&format!("{p}ffn_gate_exps.weight"))?;
        let up = self.weights.matrix(&format!("{p}ffn_up_exps.weight"))?;
        let down = self.weights.matrix(&format!("{p}ffn_down_exps.weight"))?;
        let params = |m: &Matrix| ColumnParams {
            in_dim: m.in_dim as u32,
            out_dim: m.out_dim as u32,
            rows: 1,
            in_stride: m.in_dim as u32,
            out_stride: m.out_dim as u32,
            expert_words: m.words as u32,
            expert_meta: m.scales as u32,
            used: used as u32,
        };
        let ((gc, gm), (uc, um), (dc, dm)) = (self.codes(&gate), self.codes(&up), self.codes(&down));
        let (h, x, mid) = if self.half_experts { ("h_", &a.mixed_h, &a.experts_h) } else { ("", &a.mixed, &a.experts) };
        let shared_down = |cmd: &mut Commands| {
            cmd.overlap();
            self.linear(cmd, &format!("{p}ffn_down_shexp.weight"), &a.shared_h, &a.shared, n)
        };
        if n >= GROUPED_ROWS {
            // Rows that share an expert share the decoding of its weights.
            let pairs = n * used;
            let step = Step { width: pairs as u32, ..Step::default() };
            let slices = Launch { groups: [pairs.div_ceil(GROUP_SLICE), 1, 1], threads: [GROUP_SLICE, 1, 1], shared: 0 };
            let (counts, base, ranks) = ((&a.group_counts).into(), (&a.group_base).into(), (&a.group_ranks).into());
            self.dispatch(cmd, "moe_count", &[route, counts, ranks], step, slices)?;
            let tiles = (&a.group_tiles).into();
            self.dispatch(cmd, "moe_scan", &[counts, base, (&a.plan).into(), tiles], step, Launch::linear(1, self.config.moe.experts))?;
            self.dispatch(cmd, "moe_place", &[route, base, ranks, (&a.plan).into()], step, slices)?;
            shared_down(cmd)?;
            let most = pairs.min(self.config.moe.experts);
            // Several pairs per expert: tiles of pairs of one expert multiply them.
            let staged = |m: &Matrix| self.half_experts && n >= self.tile_rows && STAGE_EXPERT_FORMATS.contains(&m.kernel) && m.out_pad.is_multiple_of(128);
            // The tiles of a few pairs multiply them one by one (`expert_thin_*`), alongside.
            let stage = |cmd: &mut Commands, m: &Matrix, (codes, meta): (Bind<'_>, Bind<'_>), mode: &str, x: Bind<'_>, out: Bind<'_>| {
                let launch = Launch { groups: [m.out_pad / 128, pairs / TILE_PAIRS + most, 1], threads: [128, 1, 1], shared: 0 };
                let binds = [codes, meta, x, out, (&a.plan).into(), route, (&a.experts).into(), tiles];
                let kernel = format!("expert_stage_{mode}_{}", m.kernel);
                self.labelled(cmd, &format!("experts {mode} {kernel}"), &kernel, &binds, params(m), launch)?;
                cmd.overlap();
                let kernel = format!("expert_thin_{mode}_{}", m.kernel);
                self.labelled(cmd, &format!("experts {mode} {kernel}"), &kernel, &binds, params(m), launch)
            };
            let (batch, wide) = if n >= WIDE_ROWS { (8, "_b8") } else { (4, "") };
            if staged(&gate) {
                stage(cmd, &gate, (gc, gm), "gate", x.into(), (&a.experts).into())?;
                stage(cmd, &up, (uc, um), "up", x.into(), (&a.experts_h).into())?;
            } else {
                let sgs = (gate.in_dim / 256).min(4);
                let binds = [gc, gm, uc, um, x.into(), mid.into(), (&a.plan).into()];
                let launch = Launch { groups: [gate.out_pad / 32, most, 1], threads: [32 * sgs, 1, 1], shared: sgs * batch * 2 * 32 * 4 };
                let kernel = format!("expert_glu_grouped_{h}{}{wide}", gate.kernel);
                self.labelled(cmd, &format!("experts gate+up {kernel}"), &kernel, &binds, params(&gate), launch)?;
            }
            if staged(&down) {
                stage(cmd, &down, (dc, dm), "down", mid.into(), (&a.parts).into())?;
            } else {
                let sgs = (down.in_dim / 256).min(4);
                let binds = [dc, dm, mid.into(), (&a.parts).into(), route, (&a.plan).into()];
                let launch = Launch { groups: [down.out_pad / 32, most, 1], threads: [32 * sgs, 1, 1], shared: sgs * batch * 32 * 4 };
                let kernel = format!("expert_down_grouped_{h}{}{wide}", down.kernel);
                self.labelled(cmd, &format!("experts down {kernel}"), &kernel, &binds, params(&down), launch)?;
            }
            let launch = Launch { groups: [self.config.embd / 256, n, 1], threads: [256, 1, 1], shared: 0 };
            self.dispatch(cmd, "moe_sum", &[(&a.parts).into(), (&a.moe).into()], Step::default(), launch)
        } else {
            let sgs = (gate.in_dim / 256).min(4);
            let binds = [gc, gm, uc, um, x.into(), mid.into(), route];
            let launch = Launch { groups: [gate.out_pad / 32, n * used, 1], threads: [32 * sgs, 1, 1], shared: sgs * 2 * 32 * 4 };
            let kernel = format!("expert_glu_{h}{}", gate.kernel);
            self.labelled(cmd, &format!("experts gate+up {kernel}"), &kernel, &binds, params(&gate), launch)?;
            shared_down(cmd)?;
            let binds = [dc, dm, mid.into(), (&a.moe).into(), route];
            let launch = Launch { groups: [down.out_pad / 32, n, 1], threads: [32 * used, 1, 1], shared: used * 32 * 4 };
            let kernel = format!("expert_down_{h}{}", down.kernel);
            self.labelled(cmd, &format!("experts down {kernel}"), &kernel, &binds, params(&down), launch)
        }
    }

    /// The shared expert's gate and up projections, encoded to run alongside the dispatch
    /// before them. The fused kernel applies silu(gate) * up itself; the tiled path returns
    /// the number of values that `silu_mul` must still combine.
    fn shared_gate_up(&self, cmd: &mut Commands, p: &str, n: usize) -> Result<Option<usize>> {
        let a = &self.a;
        let sg = self.weights.matrix(&format!("{p}ffn_gate_shexp.weight"))?;
        let su = self.weights.matrix(&format!("{p}ffn_up_shexp.weight"))?;
        if n > 4 && TILE_FORMATS.contains(&sg.kernel) {
            cmd.overlap();
            self.linear(cmd, &format!("{p}ffn_gate_shexp.weight"), &a.mixed, &a.shared_h, n)?;
            cmd.overlap();
            self.linear(cmd, &format!("{p}ffn_up_shexp.weight"), &a.mixed, &a.shared_u, n)?;
            return Ok(Some(n * sg.out_dim));
        }
        let r = n.next_power_of_two();
        let kernel = format!("glu_{}_r{r}", sg.kernel);
        let most = self.gpu.pipeline(&kernel)?.max_threads_per_group() / 32;
        let sgs = (sg.in_dim / 256).min(8).min(16384 / (2 * r * 128)).min(most);
        let params = ColumnParams {
            in_dim: sg.in_dim as u32,
            out_dim: sg.out_dim as u32,
            rows: n as u32,
            in_stride: sg.in_dim as u32,
            out_stride: sg.out_dim as u32,
            expert_words: 0,
            expert_meta: 0,
            used: 1,
        };
        let ((gc, gm), (uc, um)) = (self.codes(&sg), self.codes(&su));
        let binds = [gc, gm, uc, um, (&a.mixed).into(), (&a.shared_h).into(), (&a.none).into()];
        let launch = Launch { groups: [sg.out_pad / 32, 1, 1], threads: [32 * sgs, 1, 1], shared: sgs * 2 * r * 32 * 4 };
        cmd.overlap();
        self.labelled(cmd, &format!("shared gate+up {kernel}"), &kernel, &binds, params, launch)?;
        Ok(None)
    }

    fn ple(&self, cmd: &mut Commands, il: usize, n: usize, groups: usize, verify: u32) -> Result<()> {
        let a = &self.a;
        let p = format!("blk.{il}.");
        self.linear(cmd, &format!("{p}ple_key.weight"), &a.emb, &a.ple_key, n)?;
        self.linear(cmd, &format!("{p}ple_value.weight"), &a.emb, &a.ple_value, n)?;
        let (norm_key, norm_query, norm_conv) = (
            self.vector(&format!("{p}ple_norm_key.weight"))?,
            self.vector(&format!("{p}ple_norm_query.weight"))?,
            self.vector(&format!("{p}ple_norm_conv.weight"))?,
        );
        // Every row at once: the normalized rows first, which the convolution of the later rows
        // reads; then the history moves past the cycle's rows, unless it verifies a draft.
        let step = Step { width: groups as u32, eps: self.config.eps, ..Step::default() };
        let launch = Launch { groups: [self.config.streams, n, 1], threads: [256, 1, 1], shared: 0 };
        let binds = [(&a.ple_key).into(), (&a.ple_value).into(), (&a.res).into(), norm_key, norm_query, norm_conv, (&a.ple_stash).into()];
        self.dispatch(cmd, "ple_norm", &binds, step, launch).context("PLE")?;
        let binds = [
            (&a.ple_key).into(),
            (&a.ple_value).into(),
            (&a.res).into(),
            norm_key,
            norm_query,
            norm_conv,
            self.vector(&format!("{p}ple_conv1d.weight"))?,
            (&self.state.ple).into(),
            (&a.groups).into(),
            (&a.ple_stash).into(),
        ];
        self.dispatch(cmd, "ple_apply", &binds, step, launch).context("PLE")?;
        if verify == 0 {
            let binds = [(&self.state.ple).into(), (&a.ple_stash).into(), (&a.groups).into()];
            let width = self.config.streams * self.config.embd;
            self.dispatch(cmd, "ple_commit", &binds, Step::default(), Launch { groups: [width / 256, groups, 1], threads: [256, 1, 1], shared: 0 })?;
        }
        Ok(())
    }
}
