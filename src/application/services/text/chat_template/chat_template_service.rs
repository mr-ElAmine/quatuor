//! The chat format of Qwen4, as the template stored in the GGUF renders it.
//!
//! The template's own text, with its control tokens, is encoded with special tokens on;
//! message text is encoded with them off, piece by piece, as the Qwen4 encoder does, so
//! a message that spells `<|im_end|>` ends no turn.

use crate::application::services::text::chat_template::chat_error_code::CHAT_MISSING_TOKEN;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::settings::prompt_settings_types::PromptSettings;
use crate::domain::text::chat_types::{Effort, Message, Role};

pub struct ChatTemplateService<'a> {
    tokenizer: &'a dyn TokenizerServiceInterface,
    tokens: Vec<u32>,
}

impl ChatTemplateService<'_> {
    fn template(&mut self, text: &str) -> Result<(), AppError> {
        self.tokens.extend(self.tokenizer.encode(text, true)?);
        Ok(())
    }

    fn data(&mut self, text: &str) -> Result<(), AppError> {
        self.tokens.extend(self.tokenizer.encode(text, false)?);
        Ok(())
    }
}

impl ChatTemplateService<'_> {
    fn header(&mut self, effort: Effort) -> Result<(), AppError> {
        self.template(&format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", effort.name()))
    }

    fn message(&mut self, message: &Message) -> Result<(), AppError> {
        match message.role() {
            Role::System | Role::User => {
                let role = if message.role() == Role::System { "system" } else { "user" };
                self.template(&format!("<|im_start|>{role}\n"))?;
                self.data(message.content())?;
                self.template("<|im_end|>\n")
            }
            Role::Assistant => {
                self.template("<|im_start|>assistant\n<think>")?;
                self.data(message.reasoning().unwrap_or("").trim())?;
                self.template("</think>")?;
                self.data(message.content().trim())?;
                self.template("<|im_end|>\n")
            }
            Role::Tool => {
                self.template("<|im_start|>tool\n")?;
                self.data(message.content())?;
                self.template("\n<|im_end|>\n")
            }
        }
    }
}

impl ChatTemplateService<'_> {
    pub fn tokens(tokenizer: &dyn TokenizerServiceInterface, prompt: &PromptSettings) -> Result<Vec<u32>, AppError> {
        if prompt.chat() { Self::prompt(tokenizer, &[Message::new(Role::User, prompt.text())], prompt.effort()) } else { tokenizer.encode(prompt.text(), true) }
    }

    pub fn token(tokenizer: &dyn TokenizerServiceInterface, text: &str) -> Result<u32, AppError> {
        tokenizer.token_id(text).or_fail(CHAT_MISSING_TOKEN, || format!("no token {text:?}"))
    }

    /// The prompt tokens of a conversation, ending with the opening of the assistant's turn.
    pub fn prompt(tokenizer: &dyn TokenizerServiceInterface, messages: &[Message], effort: Effort) -> Result<Vec<u32>, AppError> {
        let mut b = ChatTemplateService { tokenizer, tokens: Vec::new() };
        b.header(effort)?;
        for message in messages {
            b.message(message)?;
        }
        b.template(if effort == Effort::Off { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n<think>" })?;
        Ok(b.tokens)
    }

    /// The length of a conversation's head: the tokens of its leading system messages and of
    /// the effort line before them, which agents that share a system prompt have in common. The
    /// prompt starts with them, since each piece is encoded on its own. Without a system
    /// message, 0.
    pub fn head(tokenizer: &dyn TokenizerServiceInterface, messages: &[Message], effort: Effort) -> Result<usize, AppError> {
        let leading = messages.iter().take_while(|m| m.role() == Role::System).count();
        if leading == 0 {
            return Ok(0);
        }
        let mut b = ChatTemplateService { tokenizer, tokens: Vec::new() };
        b.header(effort)?;
        for message in &messages[..leading] {
            b.message(message)?;
        }
        Ok(b.tokens.len())
    }
}
