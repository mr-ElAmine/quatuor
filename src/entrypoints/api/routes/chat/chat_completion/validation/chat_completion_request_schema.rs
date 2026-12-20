use serde::Deserialize;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::text::chat_types::{Effort, Message, Role};
use crate::entrypoints::api::api_error_code::API_INVALID;

#[derive(Deserialize)]
pub struct ChatCompletionRequestSchema {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    reasoning_effort: Option<String>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Content,
}

/// A message's content: a string, or a list of parts whose texts are joined.
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    #[serde(default)]
    text: String,
}

impl ChatCompletionRequestSchema {
    pub fn parse(body: &[u8]) -> Result<Self, AppError> {
        serde_json::from_slice(body).or_fail(API_INVALID, || String::from("invalid request"))
    }

    pub fn translate(self, default_effort: Effort, default_tokens: usize) -> Result<(Vec<Message>, Effort, usize, bool), AppError> {
        let messages = self
            .messages
            .into_iter()
            .map(|m| {
                let role = match &*m.role {
                    "system" | "developer" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "tool" => Role::Tool,
                    other => return Err(AppError::new(API_INVALID, format!("unknown role {other:?}"))),
                };
                let text = match m.content {
                    Content::Text(text) => text,
                    Content::Parts(parts) => parts.into_iter().map(|p| p.text).collect(),
                };
                Ok(Message::new(role, text))
            })
            .collect::<Result<Vec<_>, AppError>>()?;
        let effort = match self.reasoning_effort.as_deref() {
            None => default_effort,
            Some("none" | "off" | "minimal") => Effort::Off,
            Some("low") => Effort::Low,
            Some("medium" | "high") => Effort::High,
            Some("xhigh") => Effort::XHigh,
            Some(other) => return Err(AppError::new(API_INVALID, format!("unknown reasoning_effort {other:?}"))),
        };
        let limit = self.max_completion_tokens.or(self.max_tokens).unwrap_or(default_tokens).max(1);
        Ok((messages, effort, limit, self.stream))
    }
}
