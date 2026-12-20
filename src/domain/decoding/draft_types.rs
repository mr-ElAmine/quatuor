use crate::domain::kernel::kernel_abi_types::D_BLOCK;

/// The tokens a draft proposes after an anchor, and its probability of each (its own
/// softmax, before the selector's transitions).
#[derive(Clone, Copy, Debug, Default)]
pub struct Proposal {
    tokens: [u32; D_BLOCK - 1],
    probabilities: [f32; D_BLOCK - 1],
}

impl Proposal {
    /// The threshold of `Proposal::budget` for a verify cycle of `streams` streams. Below 8, the
    /// cycle reads its weights for few rows and one more row costs little; from 8, each row costs
    /// its share of the computation. On the bench, against one threshold for all: at 1 stream 0.6
    /// makes 9 % more tokens per second than 0.7; at 16 streams 0.7 makes 1.3 % (pages of the PLE
    /// table in memory) to 2.8 % (read from the disk) more than 0.6, 0.8 and 0.9 no more; at 4 and
    /// 8 streams 0.6 and 0.7 are equal.
    pub fn default_threshold(streams: usize) -> f32 {
        if streams < 8 { 0.6 } else { 0.7 }
    }

    pub fn new(rows: &[u32], chosen: &[u32], probability: &[f32]) -> Self {
        let mut path = Self::default();
        for k in 0..D_BLOCK - 1 {
            path.tokens[k] = rows[chosen[k] as usize];
            path.probabilities[k] = probability[k];
        }
        path
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }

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

impl DraftSnapshot {
    pub fn new(filled: usize) -> Self {
        Self { filled, keys: Vec::default(), values: Vec::default() }
    }

    pub fn append_layer(&mut self, keys: &[f32], values: &[f32]) {
        self.keys.extend_from_slice(keys);
        self.values.extend_from_slice(values);
    }

    pub fn filled(&self) -> usize {
        self.filled
    }

    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}
