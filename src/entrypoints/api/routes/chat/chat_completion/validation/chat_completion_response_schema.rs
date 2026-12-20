use serde::Serialize;

use crate::domain::serving::serving_types::Summary;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_usage_schema::ChatCompletionUsageSchema;

#[derive(Serialize)]
pub struct ChatCompletionResponseSchema<'a> {
    choices: [Choice<'a>; 1],
    created: u64,
    id: &'a str,
    model: &'a str,
    object: &'static str,
    usage: ChatCompletionUsageSchema,
}

#[derive(Serialize)]
struct Choice<'a> {
    finish_reason: &'static str,
    index: u32,
    message: Answer<'a>,
}

#[derive(Serialize)]
struct Answer<'a> {
    content: &'a str,
    role: &'static str,
}

impl<'a> ChatCompletionResponseSchema<'a> {
    pub fn new(model: &'a str, id: &'a str, created: u64, content: &'a str, summary: &Summary) -> Self {
        let choice = Choice { finish_reason: ChatCompletionUsageSchema::reason(summary), index: 0, message: Answer { content, role: "assistant" } };
        Self { choices: [choice], created, id, model, object: "chat.completion", usage: ChatCompletionUsageSchema::new(summary) }
    }
}
