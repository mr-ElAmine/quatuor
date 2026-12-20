use std::ops::AddAssign;

use arrayvec::ArrayVec;

use crate::domain::decoding::decoding_constants::{MAX_BLOCKS, MAX_ROWS};
use crate::domain::decoding::draft_types::DraftSnapshot;

/// The rows of a cycle that get the head (output norm, LM head, argmax).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Heads {
    /// Every row: at most `VERIFY_ROWS` rows.
    Every,
    /// The last row of each stream: a prompt read needs only the token after it.
    Last,
}

/// Where the time of a cycle went, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CycleTime {
    /// Embeddings, PLE rows and row descriptions written by the CPU.
    inputs: f64,
    /// Encoding the command buffer.
    encode: f64,
    /// From the commit to the end of the wait.
    wait: f64,
    /// The GPU's own start-to-end time.
    gpu: f64,
}

impl CycleTime {
    pub fn new(inputs: f64, encode: f64, wait: f64, gpu: f64) -> Self {
        Self { inputs, encode, wait, gpu }
    }

    pub fn inputs(&self) -> f64 {
        self.inputs
    }

    pub fn encode(&self) -> f64 {
        self.encode
    }

    pub fn wait(&self) -> f64 {
        self.wait
    }

    pub fn gpu(&self) -> f64 {
        self.gpu
    }
}

/// Sums the times of cycles, part by part.
impl AddAssign for CycleTime {
    fn add_assign(&mut self, other: Self) {
        self.inputs += other.inputs;
        self.encode += other.encode;
        self.wait += other.wait;
        self.gpu += other.gpu;
    }
}

/// A slot's state at the end of a history (`TargetModelService::snapshot`): what `restore` needs to resume the stream
/// there.
pub struct SlotSnapshot {
    /// The history whose end the state is.
    tokens: Vec<u32>,
    conv: Vec<f32>,
    /// In half precision, as the target keeps it.
    ssm: Vec<u16>,
    ple: Vec<f32>,
    /// `[QSA layer][position][kv heads × head]` in half precision, or empty.
    keys: Vec<u16>,
    values: Vec<u16>,
    /// With an indexer: `[QSA layer][position][128]` and `[QSA layer][block][128]`, bf16.
    index_keys: Vec<u16>,
    index_blocks: Vec<u16>,
}

impl SlotSnapshot {
    pub fn new(
        tokens: Vec<u32>,
        conv: Vec<f32>,
        ssm: Vec<u16>,
        ple: Vec<f32>,
        keys: Vec<u16>,
        values: Vec<u16>,
        index_keys: Vec<u16>,
        index_blocks: Vec<u16>,
    ) -> Self {
        Self { tokens, conv, ssm, ple, keys, values, index_keys, index_blocks }
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn conv(&self) -> &[f32] {
        &self.conv
    }

    pub fn ssm(&self) -> &[u16] {
        &self.ssm
    }

    pub fn ple(&self) -> &[f32] {
        &self.ple
    }

    pub fn keys(&self) -> &[u16] {
        &self.keys
    }

    pub fn values(&self) -> &[u16] {
        &self.values
    }

    pub fn index_keys(&self) -> &[u16] {
        &self.index_keys
    }

    pub fn index_blocks(&self) -> &[u16] {
        &self.index_blocks
    }

    pub fn bytes(&self) -> usize {
        4 * (self.conv.len() + self.ple.len()) + 2 * (self.ssm.len() + self.keys.len() + self.values.len() + self.index_keys.len() + self.index_blocks.len())
    }
}

pub type CycleRows = ArrayVec<(usize, u32), MAX_ROWS>;
pub type Requests = ArrayVec<(usize, u32), MAX_BLOCKS>;

pub struct DecoderSnapshot {
    target: SlotSnapshot,
    draft: Option<DraftSnapshot>,
}

impl DecoderSnapshot {
    pub fn new(target: SlotSnapshot, draft: Option<DraftSnapshot>) -> Self {
        Self { target, draft }
    }

    pub fn target(&self) -> &SlotSnapshot {
        &self.target
    }

    pub fn draft(&self) -> Option<&DraftSnapshot> {
        self.draft.as_ref()
    }
}

pub type Tokens = ArrayVec<u32, MAX_BLOCKS>;
pub type ReadingLeaders<'a> = ArrayVec<(&'a [u32], usize, usize), MAX_BLOCKS>;
pub type ReadingParts = ArrayVec<(usize, usize, usize), MAX_BLOCKS>;
