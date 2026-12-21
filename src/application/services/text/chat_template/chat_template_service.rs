//! The chat format of Qwen4, as the template stored in the GGUF renders it.
//!
//! The template's own text, with its control tokens, is encoded with special tokens on;
//! message text is encoded with them off, piece by piece, as the Qwen4 encoder does, so
//! a message that spells `<|im_end|>` ends no turn.

use crate::application::services::text::chat_template::chat_error_code::CHAT_MISSING_TOKEN;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::serving::serving_types::Event;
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
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    pub fn render_call(name: &str, parameters: &[(String, String)]) -> String {
        let mut body = format!("\n<function={name}>\n");
        for (key, value) in parameters {
            body.push_str("<parameter=");
            body.push_str(key);
            body.push_str(">\n");
            body.push_str(value);
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");
        body
    }

    pub fn function(body: &str) -> Option<(&str, &str)> {
        body.trim().strip_prefix("<function=")?.strip_suffix("</function>")?.split_once('>')
    }

    /// Remove only the two line breaks added by the template itself.
    pub fn parameter(body: &str) -> Option<(&str, &str, &str)> {
        let (key, rest) = body.trim_start().strip_prefix("<parameter=")?.split_once('>')?;
        let (raw, tail) = rest.split_once("</parameter>")?;
        let text = raw.strip_prefix('\n').unwrap_or(raw);
        Some((key, text.strip_suffix('\n').unwrap_or(text), tail))
    }

    fn header(&mut self, effort: Effort, tools: &str) -> Result<(), AppError> {
        if tools.is_empty() {
            return self.template(&format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", effort.name()));
        }
        self.template(&format!("<|im_start|>system\nReasoning effort is set to {}.\n\n# Tools\n\n", effort.name()))?;
        self.template("You may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")?;
        self.data(tools)?;
        self.template("\n</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
        self.template(Self::OPEN)?;
        self.template("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
        self.template(Self::CLOSE)?;
        self.template("<|im_end|>\n")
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
                for call in message.calls() {
                    self.template(Self::OPEN)?;
                    self.data(call)?;
                    self.template(Self::CLOSE)?;
                }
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
        Ok(Self::conversation(tokenizer, messages, effort, "")?.0)
    }

    /// The cacheable prefix and the rest of the prompt are encoded together. Different
    /// catalogs cannot share a head, even if the user's system messages are identical.
    pub fn conversation(tokenizer: &dyn TokenizerServiceInterface, messages: &[Message], effort: Effort, tools: &str) -> Result<(Vec<u32>, usize), AppError> {
        let mut b = ChatTemplateService { tokenizer, tokens: Vec::new() };
        b.header(effort, tools)?;
        let leading = messages.iter().take_while(|m| m.role() == Role::System).count();
        for message in &messages[..leading] {
            b.message(message)?;
        }
        let head = if leading == 0 && tools.is_empty() { 0 } else { b.tokens.len() };
        for message in &messages[leading..] {
            b.message(message)?;
        }
        b.template(if effort == Effort::Off { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n<think>" })?;
        Ok((b.tokens, head))
    }
}

/// Recognize actual control tokens only. Neither quoted markup nor reasoning is a call.
pub struct ToolDecoder {
    open: u32,
    close: u32,
    thinking: Option<u32>,
    single: bool,
    call: Option<Vec<u8>>,
}

impl ToolDecoder {
    pub fn new(tokenizer: &dyn TokenizerServiceInterface, effort: Effort, single: bool) -> Result<Self, AppError> {
        Ok(Self {
            open: ChatTemplateService::token(tokenizer, ChatTemplateService::OPEN)?,
            close: ChatTemplateService::token(tokenizer, ChatTemplateService::CLOSE)?,
            thinking: if effort == Effort::Off { None } else { Some(ChatTemplateService::token(tokenizer, "</think>")?) },
            single,
            call: None,
        })
    }

    pub fn stop(&self) -> Option<u32> {
        (self.single && self.thinking.is_none()).then_some(self.close)
    }

    pub fn push(&mut self, tokenizer: &dyn TokenizerServiceInterface, token: u32, pending: &mut Vec<u8>) -> Option<Event> {
        if let Some(end) = self.thinking {
            if token == end {
                self.thinking = None;
            }
            return None;
        }
        if token == self.open {
            if self.call.is_some() {
                return Some(Event::Error(String::from("nested tool call")));
            }
            self.call = Some(Vec::new());
            return None;
        }
        if token == self.close {
            return Some(match self.call.take().and_then(|bytes| String::from_utf8(bytes).ok()) {
                Some(body) => Event::Call(body),
                None => Event::Error(String::from("invalid tool call boundary")),
            });
        }
        let bytes = tokenizer.decode(&[token], false);
        if let Some(call) = &mut self.call {
            call.extend(bytes);
            return None;
        }
        pending.extend(bytes);
        let text = Event::utf8_prefix(pending);
        (!text.is_empty()).then_some(Event::Text(text))
    }

    pub fn unfinished(&self) -> bool {
        self.call.is_some()
    }
}
