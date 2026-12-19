use std::fmt::Write;

use crate::domain::kernel::label_types::Label;

/// `bench --skip`: the dispatches whose label contains one of the patterns are left out, to measure their cost (the
/// results are then wrong).
pub struct GpuSkipService {
    patterns: Vec<String>,
    /// Reused: the label of each dispatch is rendered here.
    text: String,
}

impl GpuSkipService {
    pub fn new(patterns: Vec<String>) -> Self {
        Self { patterns, text: String::new() }
    }

    /// Whether the dispatch named `label` is left out: its label contains a pattern, as V1's `Engine::labelled`.
    pub fn skips(&mut self, label: Label<'_>) -> bool {
        self.text.clear();
        // Writing into a `String` cannot fail; an empty text would match only an empty pattern.
        if write!(self.text, "{label}").is_err() {
            self.text.clear();
        }
        self.patterns.iter().any(|pattern| self.text.contains(pattern.as_str()))
    }
}
