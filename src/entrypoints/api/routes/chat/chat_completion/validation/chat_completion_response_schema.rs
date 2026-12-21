use serde::Serialize;

use crate::domain::serving::serving_types::Summary;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_tools_schema::ToolCallSchema;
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
    content: Option<&'a str>,
    role: &'static str,
    #[serde(skip_serializing_if = "<[ToolCallSchema]>::is_empty")]
    tool_calls: &'a [ToolCallSchema],
}

impl<'a> ChatCompletionResponseSchema<'a> {
    pub fn new(model: &'a str, id: &'a str, created: u64, content: &'a str, summary: &Summary) -> Self {
        let choice = Choice {
            finish_reason: ChatCompletionUsageSchema::reason(summary),
            index: 0,
            message: Answer { content: Some(content), role: "assistant", tool_calls: &[] },
        };
        Self { choices: [choice], created, id, model, object: "chat.completion", usage: ChatCompletionUsageSchema::new(summary) }
    }

    pub fn calls(mut self, calls: &'a [ToolCallSchema], finished: bool) -> Self {
        if !calls.is_empty() {
            let choice = &mut self.choices[0];
            choice.message.tool_calls = calls;
            choice.message.content = choice.message.content.filter(|s| !s.is_empty());
            if finished {
                choice.finish_reason = "tool_calls";
            }
        }
        self
    }
}
