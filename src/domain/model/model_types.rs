use std::ops::Range;

use crate::domain::model::model_ple_types::Ple;
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;

/// The trunk's sizes: its layers without the MTP block, its rows, its vocabulary, its norm epsilon and its
/// hyper-connection streams with the rank of their mixers.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelShape {
    layers: usize,
    embd: usize,
    vocab: usize,
    eps: f32,
    streams: usize,
    hc_rank: usize,
}

impl ModelShape {
    pub fn new(layers: usize, embd: usize, vocab: usize, eps: f32, streams: usize, hc_rank: usize) -> Self {
        Self { layers, embd, vocab, eps, streams, hc_rank }
    }
}

/// The hyperparameters of a `qwen4exp` GGUF (V1 `Config`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    shape: ModelShape,
    /// Gated `DeltaNet` layers (`true`) and QSA layers (`false`).
    recurrent: Vec<bool>,
    gdn: Gdn,
    attn: Attention,
    moe: Moe,
    ple: Ple,
}

impl ModelConfig {
    pub fn new(shape: ModelShape, recurrent: Vec<bool>, gdn: Gdn, attn: Attention, moe: Moe, ple: Ple) -> Self {
        Self { shape, recurrent, gdn, attn, moe, ple }
    }

    /// Trunk layers, without the MTP block.
    pub fn layers(&self) -> usize {
        self.shape.layers
    }

    pub fn embd(&self) -> usize {
        self.shape.embd
    }

    pub fn vocab(&self) -> usize {
        self.shape.vocab
    }

    pub fn eps(&self) -> f32 {
        self.shape.eps
    }

    /// Hyper-connection streams.
    pub fn streams(&self) -> usize {
        self.shape.streams
    }

    /// The rank of the hyper-connection mixers.
    pub fn hc_rank(&self) -> usize {
        self.shape.hc_rank
    }

    /// Gated `DeltaNet` layers (`true`) and QSA layers (`false`).
    pub fn recurrent(&self) -> &[bool] {
        &self.recurrent
    }

    pub fn gdn(&self) -> &Gdn {
        &self.gdn
    }

    pub fn attn(&self) -> &Attention {
        &self.attn
    }

    pub fn moe(&self) -> &Moe {
        &self.moe
    }

    pub fn ple(&self) -> &Ple {
        &self.ple
    }
}

/// The Gated `DeltaNet` layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gdn {
    conv_kernel: usize,
    head: usize,
    key_heads: usize,
    value_heads: usize,
}

impl Gdn {
    pub fn new(conv_kernel: usize, head: usize, key_heads: usize, value_heads: usize) -> Self {
        Self { conv_kernel, head, key_heads, value_heads }
    }

    pub fn conv_kernel(&self) -> usize {
        self.conv_kernel
    }

    /// Head size of keys and values.
    pub fn head(&self) -> usize {
        self.head
    }

    pub fn key_heads(&self) -> usize {
        self.key_heads
    }

    pub fn value_heads(&self) -> usize {
        self.value_heads
    }

    pub fn key_dim(&self) -> usize {
        self.head * self.key_heads
    }

    pub fn value_dim(&self) -> usize {
        self.head * self.value_heads
    }

    /// Channels of the short convolution: q, k and v.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// The QSA indexer of the attention layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionIndexer {
    heads: usize,
    head: usize,
    top_k: usize,
    pool: usize,
}

impl AttentionIndexer {
    pub fn new(heads: usize, head: usize, top_k: usize, pool: usize) -> Self {
        Self { heads, head, top_k, pool }
    }
}

/// The QSA attention layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    heads: usize,
    kv_heads: usize,
    head: usize,
    rope_dims: usize,
    rope_base: f64,
    indexer: AttentionIndexer,
}

impl Attention {
    pub fn new(heads: usize, kv_heads: usize, head: usize, rope_dims: usize, rope_base: f64, indexer: AttentionIndexer) -> Self {
        Self { heads, kv_heads, head, rope_dims, rope_base, indexer }
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    pub fn head(&self) -> usize {
        self.head
    }

    pub fn rope_dims(&self) -> usize {
        self.rope_dims
    }

    pub fn rope_base(&self) -> f64 {
        self.rope_base
    }

    pub fn indexer_heads(&self) -> usize {
        self.indexer.heads
    }

    pub fn indexer_head(&self) -> usize {
        self.indexer.head
    }

    /// Tokens the QSA indexer keeps; a context within it is attended densely.
    pub fn indexer_top_k(&self) -> usize {
        self.indexer.top_k
    }

    /// Tokens per block of the QSA indexer (`attention.compress_ratios`).
    pub fn pool(&self) -> usize {
        self.indexer.pool
    }
}

/// The mixture of experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Moe {
    experts: usize,
    used: usize,
    ffn: usize,
    shared_ffn: usize,
}

impl Moe {
    pub fn new(experts: usize, used: usize, ffn: usize, shared_ffn: usize) -> Self {
        Self { experts, used, ffn, shared_ffn }
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn ffn(&self) -> usize {
        self.ffn
    }

    pub fn shared_ffn(&self) -> usize {
        self.shared_ffn
    }
}

/// The draft's sizes, from its config.json.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftShape {
    layers: usize,
    embd: usize,
    heads: usize,
    kv_heads: usize,
    head: usize,
    ffn: usize,
    eps: f32,
    rope_base: f64,
}

impl DraftShape {
    pub fn new(layers: usize, embd: usize, heads: usize, kv_heads: usize, head: usize, ffn: usize, eps: f32, rope_base: f64) -> Self {
        Self { layers, embd, heads, kv_heads, head, ffn, eps, rope_base }
    }
}

/// The draft's shape, from its config.json (V1 `DraftConfig`).
#[derive(Clone, Debug, PartialEq)]
pub struct DraftConfig {
    shape: DraftShape,
    /// Target layers whose next layer's block input the draft reads.
    targets: Vec<usize>,
    mask: u32,
    window: usize,
    rank: usize,
}

impl DraftConfig {
    pub fn new(shape: DraftShape, targets: Vec<usize>, mask: u32, window: usize, rank: usize) -> Self {
        Self { shape, targets, mask, window, rank }
    }

    pub fn layers(&self) -> usize {
        self.shape.layers
    }

    pub fn embd(&self) -> usize {
        self.shape.embd
    }

    pub fn heads(&self) -> usize {
        self.shape.heads
    }

    pub fn kv_heads(&self) -> usize {
        self.shape.kv_heads
    }

    pub fn head(&self) -> usize {
        self.shape.head
    }

    pub fn ffn(&self) -> usize {
        self.shape.ffn
    }

    pub fn eps(&self) -> f32 {
        self.shape.eps
    }

    pub fn rope_base(&self) -> f64 {
        self.shape.rope_base
    }

    /// Target layers whose next layer's block input the draft reads.
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }

    pub fn mask(&self) -> u32 {
        self.mask
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn rank(&self) -> usize {
        self.rank
    }
}

/// A tensor of a model file: its name, its storage type as the weights loader sees it, its dimensions in GGUF order
/// (`dims[0]` is the row length), the byte range it is stored in, in shard `shard`, and whether the loader re-lays
/// it as a matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRef {
    name: String,
    format: GgmlType,
    dims: Vec<usize>,
    shard: usize,
    range: Range<usize>,
    matrix: bool,
}

impl TensorRef {
    /// A tensor of the target's GGUF: a matrix when it has rows of whole super-blocks in a format of the column
    /// kernels (V1 `is_matrix`).
    pub fn target(name: String, format: GgmlType, dims: Vec<usize>, shard: usize, range: Range<usize>) -> Self {
        let matrix = dims.len() >= 2 && dims[0].is_multiple_of(256) && ColumnMatrix::of(format).is_some();
        Self { name, format, dims, shard, range, matrix }
    }

    /// A bfloat16 tensor of the draft's file: a matrix when it is a 2-D `.weight` of rows of whole super-blocks, then
    /// `Q8_0` with `quantize`, except the codebooks (V1 `Draft::open`).
    pub fn draft(name: String, dims: Vec<usize>, quantize: bool, range: Range<usize>) -> Self {
        let matrix = dims.len() == 2 && dims[0].is_multiple_of(256) && name.ends_with(".weight");
        let format = if quantize && matrix && !name.contains("codebook") { GgmlType::Q8_0 } else { GgmlType::Bf16 };
        Self { name, format, dims, shard: 0, range, matrix }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn format(&self) -> GgmlType {
        self.format
    }

    /// GGUF order: `dims[0]` is the contiguous dimension (the row length of a matrix).
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn shard(&self) -> usize {
        self.shard
    }

    /// The bytes of the tensor in its file, as the file stores it.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    pub fn is_matrix(&self) -> bool {
        self.matrix
    }

    /// Number of elements of one row (`dims[0]`).
    pub fn row_len(&self) -> usize {
        self.dims.first().copied().unwrap_or(1)
    }

    /// Number of rows (the product of every dimension but the first).
    pub fn rows(&self) -> usize {
        self.dims.iter().skip(1).product()
    }
}

/// The rows of a tensor that a repack reads: all of them, the rows of one expert of a 3-D expert tensor, or the
/// listed rows in their order (the draft's head, from the target's output rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSelection<'a> {
    All,
    Expert(usize),
    Rows(&'a [u32]),
}
