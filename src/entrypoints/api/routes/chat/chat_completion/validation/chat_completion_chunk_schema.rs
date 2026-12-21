use serde::Serialize;

use crate::domain::serving::serving_types::Summary;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_tools_schema::ToolCallSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_usage_schema::ChatCompletionUsageSchema;

#[derive(Serialize)]
pub struct ChatCompletionChunkSchema<'a> {
    choices: [ChunkChoice<'a>; 1],
    created: u64,
    id: &'a str,
    model: &'a str,
    object: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatCompletionUsageSchema>,
}

#[derive(Serialize)]
struct ChunkChoice<'a> {
    delta: Delta<'a>,
    finish_reason: Option<&'static str>,
    index: u32,
}

#[derive(Serialize)]
struct Delta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<[&'a ToolCallSchema; 1]>,
}

impl<'a> ChatCompletionChunkSchema<'a> {
    pub fn new(model: &'a str, id: &'a str, created: u64, content: Option<&'a str>, first: bool, summary: Option<&Summary>) -> Self {
        let delta = Delta { content, role: first.then_some("assistant"), tool_calls: None };
        let choice = ChunkChoice { delta, finish_reason: summary.map(ChatCompletionUsageSchema::reason), index: 0 };
        Self { choices: [choice], created, id, model, object: "chat.completion.chunk", usage: summary.map(ChatCompletionUsageSchema::new) }
    }

    pub fn call(mut self, call: &'a ToolCallSchema) -> Self {
        self.choices[0].delta.tool_calls = Some([call]);
        self
    }

    pub fn finish_calls(mut self) -> Self {
        self.choices[0].finish_reason = Some("tool_calls");
        self
    }
}
