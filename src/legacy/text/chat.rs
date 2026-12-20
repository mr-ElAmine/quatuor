//! The chat format of Qwen4, as the template stored in the GGUF renders it.
//!
//! The template's own text, with its control tokens, is encoded with special tokens on;
//! message text is encoded with them off, piece by piece, as the Qwen4 encoder does, so
//! a message that spells `<|im_end|>` ends no turn.

use anyhow::Result;

use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::legacy::legacy_shim::LegacyResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Effort {
    XHigh,
    #[default]
    High,
    Low,
    Off,
}

impl Effort {
    pub fn name(self) -> &'static str {
        match self {
            Effort::XHigh => "xhigh",
            Effort::High => "high",
            Effort::Low => "low",
            Effort::Off => "off",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The reasoning of an earlier assistant turn.
    pub reasoning: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning: None }
    }
}

struct Builder<'a> {
    tokenizer: &'a dyn TokenizerServiceInterface,
    tokens: Vec<u32>,
}

impl Builder<'_> {
    fn template(&mut self, text: &str) -> Result<()> {
        self.tokens.extend(self.tokenizer.encode(text, true).legacy()?);
        Ok(())
    }

    fn data(&mut self, text: &str) -> Result<()> {
        self.tokens.extend(self.tokenizer.encode(text, false).legacy()?);
        Ok(())
    }
}

impl Builder<'_> {
    fn header(&mut self, effort: Effort) -> Result<()> {
        self.template(&format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", effort.name()))
    }

    fn message(&mut self, message: &Message) -> Result<()> {
        match message.role {
            Role::System | Role::User => {
                let role = if message.role == Role::System { "system" } else { "user" };
                self.template(&format!("<|im_start|>{role}\n"))?;
                self.data(&message.content)?;
                self.template("<|im_end|>\n")
            }
            Role::Assistant => {
                self.template("<|im_start|>assistant\n<think>")?;
                self.data(message.reasoning.as_deref().unwrap_or("").trim())?;
                self.template("</think>")?;
                self.data(message.content.trim())?;
                self.template("<|im_end|>\n")
            }
            Role::Tool => {
                self.template("<|im_start|>tool\n")?;
                self.data(&message.content)?;
                self.template("\n<|im_end|>\n")
            }
        }
    }
}

/// The prompt tokens of a conversation, ending with the opening of the assistant's turn.
pub fn prompt(tokenizer: &dyn TokenizerServiceInterface, messages: &[Message], effort: Effort) -> Result<Vec<u32>> {
    let mut b = Builder { tokenizer, tokens: Vec::new() };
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
pub fn head(tokenizer: &dyn TokenizerServiceInterface, messages: &[Message], effort: Effort) -> Result<usize> {
    let leading = messages.iter().take_while(|m| m.role == Role::System).count();
    if leading == 0 {
        return Ok(0);
    }
    let mut b = Builder { tokenizer, tokens: Vec::new() };
    b.header(effort)?;
    for message in &messages[..leading] {
        b.message(message)?;
    }
    Ok(b.tokens.len())
}
