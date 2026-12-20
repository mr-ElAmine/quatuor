use std::path::PathBuf;

pub struct TokenizeSettings {
    target: PathBuf,
    special: bool,
    chat: bool,
    text: String,
}

impl TokenizeSettings {
    pub fn new(target: PathBuf, special: bool, chat: bool, text: String) -> Self {
        Self { target, special, chat, text }
    }

    pub fn target(&self) -> &std::path::Path {
        &self.target
    }

    pub fn special(&self) -> bool {
        self.special
    }

    pub fn chat(&self) -> bool {
        self.chat
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}
