/// The hash of the PLE n-grams: one multiplier per n-gram position, one offset and one table size per head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleHash {
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab_sizes: Vec<u64>,
}

impl PleHash {
    pub fn new(multipliers: Vec<u64>, offsets: Vec<u64>, vocab_sizes: Vec<u64>) -> Self {
        Self { multipliers, offsets, vocab_sizes }
    }
}

/// The per-layer embedding of hashed n-grams: the layer it joins, its n-gram size, its heads and their table rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ple {
    layer: usize,
    ngram: usize,
    heads_per_ngram: usize,
    conv_kernel: usize,
    head: usize,
    eos: u32,
    hash: PleHash,
}

impl Ple {
    pub fn new(layer: usize, ngram: usize, heads_per_ngram: usize, conv_kernel: usize, head: usize, eos: u32, hash: PleHash) -> Self {
        Self { layer, ngram, heads_per_ngram, conv_kernel, head, eos, hash }
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn ngram(&self) -> usize {
        self.ngram
    }

    pub fn conv_kernel(&self) -> usize {
        self.conv_kernel
    }

    /// The width of one head's table row.
    pub fn head(&self) -> usize {
        self.head
    }

    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Writes into `rows`, one per head, the table rows of the n-gram hash for the token at `pos` of `tokens`: the
    /// token and its predecessors, cut at the sequence start or at an end-of-sequence token (V1 `ple_rows`).
    pub fn rows(&self, tokens: &[u32], pos: usize, rows: &mut [usize]) {
        let eos = u64::from(self.eos);
        let mut cut = false;
        // V1 hashes each n-gram from scratch; the XOR of the products of its positions is the same built up.
        let mut mixed = u64::from(tokens[pos]).wrapping_mul(self.hash.multipliers[0]);
        for n in 2..=self.ngram {
            let back = n - 1;
            let previous = if cut || pos < back { None } else { Some(u64::from(tokens[pos - back])) };
            cut = cut || previous.is_none() || previous == Some(eos);
            let context = if cut { eos } else { previous.unwrap_or(eos) };
            mixed ^= context.wrapping_mul(self.hash.multipliers[back]);
            let first = (n - 2) * self.heads_per_ngram;
            for (h, row) in rows.iter_mut().enumerate().skip(first).take(self.heads_per_ngram) {
                *row = (mixed % self.hash.vocab_sizes[h] + self.hash.offsets[h]) as usize;
            }
        }
    }
}
