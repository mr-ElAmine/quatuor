use std::path::PathBuf;

use crate::domain::settings::prompt_settings_types::PromptSettings;

pub struct ReferenceSettings {
    target: PathBuf,
    prompt: PromptSettings,
    max_tokens: usize,
    top: usize,
}

impl ReferenceSettings {
    pub fn new(target: PathBuf, prompt: PromptSettings, max_tokens: usize, top: usize) -> Self {
        Self { target, prompt, max_tokens, top }
    }

    pub fn target(&self) -> &std::path::Path {
        &self.target
    }

    pub fn prompt(&self) -> &PromptSettings {
        &self.prompt
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn top(&self) -> usize {
        self.top
    }
}
