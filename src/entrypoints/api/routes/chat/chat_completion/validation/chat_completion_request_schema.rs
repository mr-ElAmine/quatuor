use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::text::chat_types::{Effort, Message, Role};
use crate::entrypoints::api::api_error_code::API_INVALID;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_tools_schema::{ToolCallSchema, Tools};

#[derive(Deserialize)]
pub struct ChatCompletionRequestSchema {
    messages: Vec<ChatMessage>,
    user: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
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
    tool_calls: Option<Vec<ToolCallSchema>>,
    tool_call_id: Option<String>,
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
    /// Scheduling metadata never enters the chat template.
    pub fn take_user(&mut self) -> Option<String> {
        match self.user.take() {
            Some(Value::String(user)) if !user.is_empty() => Some(user),
            _ => None,
        }
    }

    pub fn parse(body: &[u8]) -> Result<Self, AppError> {
        let mut request: Self = serde_json::from_slice(body)
            .or_else(|error| {
                // Only an assistant making calls may omit content or use null. Keep
                // the original location and message for every other decoding error.
                let Ok(mut raw) = serde_json::from_slice::<Value>(body) else { return Err(error) };
                let mut changed = false;
                if let Some(messages) = raw.get_mut("messages").and_then(Value::as_array_mut) {
                    for message in messages {
                        if message["role"] == "assistant"
                            && message["content"].is_null()
                            && message["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty())
                        {
                            message["content"] = Value::String(String::new());
                            changed = true;
                        }
                    }
                }
                if changed { serde_json::from_value(raw) } else { Err(error) }
            })
            .or_fail(API_INVALID, || String::from("invalid request"))?;
        request.order_results()?;
        Ok(request)
    }

    pub fn take_tools(&mut self) -> Result<Tools, AppError> {
        Tools::new(self.tools.take().unwrap_or_default(), self.tool_choice.as_ref(), self.parallel_tool_calls.unwrap_or(true))
    }

    /// The client may finish parallel work in any order. The model associates
    /// the adjacent results by position, so restore the assistant's order.
    fn order_results(&mut self) -> Result<(), AppError> {
        let history = self.messages.iter().any(|m| m.tool_call_id.is_some() || m.tool_calls.as_ref().is_some_and(|v| !v.is_empty()));
        if !history && self.tools.as_ref().is_none_or(Vec::is_empty) {
            return Ok(());
        }
        let mut rest = self.messages.as_mut_slice();
        while let Some((message, tail)) = rest.split_first_mut() {
            if message.role == "tool" || message.tool_call_id.is_some() {
                return Err(AppError::new(API_INVALID, "unexpected tool result"));
            }
            let calls = message.tool_calls.as_deref().unwrap_or_default();
            if calls.is_empty() {
                rest = tail;
                continue;
            }
            if message.role != "assistant" || calls.len() > tail.len() {
                return Err(AppError::new(API_INVALID, "expected assistant calls followed by their results"));
            }
            let (results, next) = tail.split_at_mut(calls.len());
            let mut positions = BTreeMap::new();
            for (index, call) in calls.iter().enumerate() {
                if positions.insert(call.id(), index).is_some() {
                    return Err(AppError::new(API_INVALID, "duplicate tool call id"));
                }
            }
            let mut seen = vec![false; calls.len()];
            for result in results.iter() {
                let key = result.tool_call_id.as_deref().unwrap_or_default();
                let &index = positions.get(key).or_fail(API_INVALID, || String::from("unknown tool_call_id"))?;
                if result.role != "tool" || seen[index] || result.tool_calls.as_ref().is_some_and(|v| !v.is_empty()) {
                    return Err(AppError::new(API_INVALID, "invalid or repeated tool result"));
                }
                seen[index] = true;
            }
            results.sort_by_key(|r| positions.get(r.tool_call_id.as_deref().unwrap_or_default()));
            rest = next;
        }
        Ok(())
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
                let calls = m.tool_calls.unwrap_or_default().iter().map(ToolCallSchema::history).collect::<Result<_, _>>()?;
                Ok(Message::new(role, text).with_calls(calls))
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
