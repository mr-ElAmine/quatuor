use serde_json::Value;

use crate::application::usecases::check::fixtures_error_code::FIXTURES_INVALID;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::text::chat_types::{Effort, Message, Role};

type TemplateCase<'a> = Result<(&'a str, Effort, Vec<Message>), AppError>;

pub struct FixturesSchema(Value);

impl FixturesSchema {
    pub fn parse(bytes: &[u8]) -> Result<Self, AppError> {
        match serde_json::from_slice(bytes) {
            Ok(value) => Ok(Self(value)),
            Err(e) => Err(AppError::new(FIXTURES_INVALID, e.to_string())),
        }
    }

    fn cases(&self, key: &str, label: &str) -> Result<impl Iterator<Item = &Value>, AppError> {
        Ok(self.0[key].as_array().or_fail(FIXTURES_INVALID, || label.to_owned())?.iter())
    }

    pub fn tokenize(&self) -> Result<impl Iterator<Item = Result<(&str, Vec<u32>), AppError>>, AppError> {
        Ok(self.cases("tokenize", "tokenize cases")?.map(|case| {
            let text = case["text"].as_str().or_fail(FIXTURES_INVALID, || String::from("text"))?;
            let ids = match serde_json::from_value(case["tokens"].clone()) {
                Ok(v) => v,
                Err(e) => return Err(AppError::new(FIXTURES_INVALID, e.to_string())),
            };
            Ok((text, ids))
        }))
    }

    pub fn templates(&self) -> Result<impl Iterator<Item = TemplateCase<'_>>, AppError> {
        Ok(self.cases("templates", "template cases")?.map(|case| {
            let rendered = case["rendered"]["prompt"].as_str().or_fail(FIXTURES_INVALID, || String::from("rendered prompt"))?;
            let effort = match case["reasoning_effort"].as_str() {
                Some("off") => Effort::Off,
                Some("low") => Effort::Low,
                Some("xhigh") => Effort::XHigh,
                _ => Effort::High,
            };
            let messages: Vec<Message> = case["messages"]
                .as_array()
                .or_fail(FIXTURES_INVALID, || String::from("messages"))?
                .iter()
                .map(|m| {
                    let role = match m["role"].as_str() {
                        Some("system") => Role::System,
                        Some("assistant") => Role::Assistant,
                        Some("tool") => Role::Tool,
                        _ => Role::User,
                    };
                    Message::new(role, m["content"].as_str().unwrap_or_default())
                })
                .collect();

            Ok((rendered, effort, messages))
        }))
    }

    pub fn greedy(&self) -> Result<impl Iterator<Item = Result<(&str, &str), AppError>>, AppError> {
        Ok(self.cases("greedy", "greedy cases")?.map(|case| {
            let prompt = case["prompt"].as_str().or_fail(FIXTURES_INVALID, || String::from("prompt"))?;
            let text = case["text"].as_str().or_fail(FIXTURES_INVALID, || String::from("text"))?;
            Ok((prompt, text))
        }))
    }
}
