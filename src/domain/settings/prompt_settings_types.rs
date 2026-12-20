use crate::domain::text::chat_types::Effort;

pub struct PromptSettings {
    chat: bool,
    effort: Effort,
    text: String,
}

impl PromptSettings {
    pub fn new(chat: bool, effort: Effort, text: String) -> Self {
        Self { chat, effort, text }
    }

    pub fn chat(&self) -> bool {
        self.chat
    }

    pub fn effort(&self) -> Effort {
        self.effort
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}
