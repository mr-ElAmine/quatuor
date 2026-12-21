use std::ops::Range;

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
    offset: usize,
    first: usize,
    second: usize,
    /// `[layer][position][kv heads × head]`, or empty.
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl DraftSnapshot {
    pub fn new(filled: usize, capacity: usize, context: usize, shared: bool) -> Self {
        // A shared prefix needs every live row. In the original slot, row t only
        // needs a backup if position t + capacity can overwrite it before context.
        let start = filled.saturating_sub(capacity);
        let end = if shared { filled } else { filled.min(context - capacity) };
        let count = end.saturating_sub(start);
        let at = start.checked_rem(capacity).unwrap_or_default();
        let first = count.min(capacity - at);
        Self { filled, offset: at, first, second: count - first, keys: Vec::default(), values: Vec::default() }
    }

    /// Physical slices in snapshot order, layer by layer, across at most one wrap.
    pub fn parts(&self, slot: usize, layers: usize, capacity: usize, row: usize) -> impl Iterator<Item = Range<usize>> + use<> {
        let spans = [(self.offset, self.first), (0, self.second)];
        (0..layers).flat_map(move |layer| {
            let base = (slot * layers + layer) * capacity;
            spans.into_iter().filter(|&(_, len)| len > 0).map(move |(offset, len)| {
                let at = (base + offset) * row;
                at..at + len * row
            })
        })
    }

    /// Reserve only the fragments kept by this mark, once for all layers.
    pub fn reserve_layers(&mut self, values_per_position: usize) {
        let count = (self.first + self.second) * values_per_position;
        self.keys.reserve_exact(count);
        self.values.reserve_exact(count);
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
