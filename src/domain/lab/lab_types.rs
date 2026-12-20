use serde::Serialize;

/// What the indexer check of `lab indexer` (`TargetModelService::check_indexer`) found: values compared, and how many
/// differ (by more than one bf16 step for `_far`). `lab indexer` prints it with `{:#?}` and journals it: its name, its
/// fields and their order are V1's.
#[derive(Debug, Default, Serialize)]
pub struct IndexerCheck {
    queries: usize,
    query_ulps: usize,
    query_far: usize,
    block_values: usize,
    block_ulps: usize,
    block_far: usize,
    sparse_rows: usize,
    scores: usize,
    /// The largest relative difference of a score.
    score_error: f32,
    /// Sparse rows whose list differs from the top blocks of their scores.
    list_differences: usize,
    attention_values: usize,
    /// The largest relative difference of an attention output (absolute below 1e-3).
    attention_error: f32,
}

impl IndexerCheck {
    /// Counts a query value: the GPU's bf16 bits against the CPU's.
    pub fn query(&mut self, gpu: u16, cpu: u16) {
        self.queries += 1;
        self.query_ulps += usize::from(gpu != cpu);
        self.query_far += usize::from(!Self::near(gpu, cpu));
    }

    /// Counts a value of a block key: the GPU's bf16 bits against the CPU's.
    pub fn block_value(&mut self, gpu: u16, cpu: u16) {
        self.block_values += 1;
        self.block_ulps += usize::from(gpu != cpu);
        self.block_far += usize::from(!Self::near(gpu, cpu));
    }

    /// Counts a row past `IDX_TOP` complete blocks, whose attention is sparse.
    pub fn sparse_row(&mut self) {
        self.sparse_rows += 1;
    }

    /// Counts a block score: the CPU's against the GPU's.
    pub fn score(&mut self, score: f32, gpu: f32) {
        self.scores += 1;
        self.score_error = self.score_error.max((score - gpu).abs() / score.abs().max(1e-6));
    }

    /// Counts a sparse row whose list of blocks `differs` from the top blocks of its scores.
    pub fn list(&mut self, differs: bool) {
        self.list_differences += usize::from(differs);
    }

    /// Counts a value of an attention output: the CPU's against the GPU's.
    pub fn attention(&mut self, expected: f32, gpu: f32) {
        self.attention_values += 1;
        self.attention_error = self.attention_error.max((expected - gpu).abs() / expected.abs().max(1e-3));
    }

    /// The two bf16 values are at most one step apart.
    fn near(a: u16, b: u16) -> bool {
        a.abs_diff(b) <= 1
    }
}
