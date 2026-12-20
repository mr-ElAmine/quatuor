use std::path::PathBuf;

pub struct EngineSettings {
    target: PathBuf,
    record: Option<PathBuf>,
    draft: Option<PathBuf>,
    draft_vocab: usize,
    draft_bf16: bool,
    exact: bool,
}

impl EngineSettings {
    pub fn new(target: PathBuf, record: Option<PathBuf>, draft: Option<PathBuf>, draft_vocab: usize, draft_bf16: bool, exact: bool) -> Self {
        Self { target, record, draft, draft_vocab, draft_bf16, exact }
    }

    pub fn target(&self) -> &std::path::Path {
        &self.target
    }

    pub fn record(&self) -> Option<&std::path::Path> {
        self.record.as_deref()
    }

    pub fn draft(&self) -> Option<&std::path::Path> {
        self.draft.as_deref()
    }

    pub fn draft_vocab(&self) -> usize {
        self.draft_vocab
    }

    pub fn draft_bf16(&self) -> bool {
        self.draft_bf16
    }

    pub fn exact(&self) -> bool {
        self.exact
    }
}
