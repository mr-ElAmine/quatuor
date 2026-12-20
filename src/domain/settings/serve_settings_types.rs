use std::path::PathBuf;

use crate::domain::text::chat_types::Effort;

pub struct ServerSettings {
    port: u16,
    max_tokens: usize,
    effort: Effort,
    slots: usize,
    context: usize,
    threshold: Option<f32>,
}

impl ServerSettings {
    pub fn new(port: u16, max_tokens: usize, effort: Effort, slots: usize, context: usize, threshold: Option<f32>) -> Self {
        Self { port, max_tokens, effort, slots, context, threshold }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn effort(&self) -> Effort {
        self.effort
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn threshold(&self) -> Option<f32> {
        self.threshold
    }
}

pub struct ServeSettings {
    target: PathBuf,
    draft: PathBuf,
    draft_vocab: usize,
    draft_bf16: bool,
    exact: bool,
    record: Option<PathBuf>,
    server: ServerSettings,
}

impl ServeSettings {
    pub fn new(target: PathBuf, draft: PathBuf, draft_vocab: usize, draft_bf16: bool, exact: bool, record: Option<PathBuf>, server: ServerSettings) -> Self {
        Self { target, draft, draft_vocab, draft_bf16, exact, record, server }
    }

    pub fn target(&self) -> &std::path::Path {
        &self.target
    }

    pub fn draft(&self) -> &std::path::Path {
        &self.draft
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

    pub fn record(&self) -> Option<&std::path::Path> {
        self.record.as_deref()
    }

    pub fn server(&self) -> &ServerSettings {
        &self.server
    }
}
