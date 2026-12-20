use std::path::PathBuf;

pub struct AgreeSettings {
    target: PathBuf,
    text: Vec<PathBuf>,
    tokens: usize,
    rows: usize,
    half_experts: bool,
    half_dense: bool,
    tile_rows: Option<usize>,
}

impl AgreeSettings {
    pub fn new(target: PathBuf, text: Vec<PathBuf>, tokens: usize, rows: usize, half_experts: bool, half_dense: bool, tile_rows: Option<usize>) -> Self {
        Self { target, text, tokens, rows, half_experts, half_dense, tile_rows }
    }

    pub fn target(&self) -> &std::path::Path {
        &self.target
    }

    pub fn text(&self) -> &[PathBuf] {
        &self.text
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn half_experts(&self) -> bool {
        self.half_experts
    }

    pub fn half_dense(&self) -> bool {
        self.half_dense
    }

    pub fn tile_rows(&self) -> Option<usize> {
        self.tile_rows
    }
}
