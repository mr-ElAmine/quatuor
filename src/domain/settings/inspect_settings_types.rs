use std::path::PathBuf;

pub struct InspectSettings {
    target: Option<PathBuf>,
    draft: Option<PathBuf>,
    peek: Option<String>,
    row: usize,
}

impl InspectSettings {
    pub fn new(target: Option<PathBuf>, draft: Option<PathBuf>, peek: Option<String>, row: usize) -> Self {
        Self { target, draft, peek, row }
    }

    pub fn target(&self) -> Option<&std::path::Path> {
        self.target.as_deref()
    }

    pub fn draft(&self) -> Option<&std::path::Path> {
        self.draft.as_deref()
    }

    pub fn peek(&self) -> Option<&str> {
        self.peek.as_deref()
    }

    pub fn row(&self) -> usize {
        self.row
    }
}
