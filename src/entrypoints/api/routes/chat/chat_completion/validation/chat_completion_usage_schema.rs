use serde::Serialize;

use crate::domain::serving::serving_types::{Finish, Summary};

#[derive(Serialize)]
pub struct ChatCompletionUsageSchema {
    completion_tokens: usize,
    prompt_tokens: usize,
    prompt_tokens_details: Details,
    timings: Timings,
    total_tokens: usize,
}

#[derive(Serialize)]
struct Details {
    cached_tokens: usize,
}

#[derive(Serialize)]
struct Timings {
    first_token: f64,
    queued: f64,
    tokens_per_second: f64,
    total: f64,
}

impl ChatCompletionUsageSchema {
    pub fn new(summary: &Summary) -> Self {
        let first_token = summary.first_token();
        let writing = summary.ended() - first_token;
        let completion_tokens = summary.completion_tokens();
        let prompt_tokens = summary.prompt_tokens();
        let tokens_per_second = if writing > 0.0 { completion_tokens.saturating_sub(1) as f64 / writing } else { 0.0 };
        Self {
            completion_tokens,
            prompt_tokens,
            prompt_tokens_details: Details { cached_tokens: summary.reused_tokens() },
            timings: Timings { first_token, queued: summary.admitted(), tokens_per_second, total: summary.ended() },
            total_tokens: prompt_tokens + completion_tokens,
        }
    }

    pub fn reason(summary: &Summary) -> &'static str {
        match summary.finish() {
            Finish::Stop => "stop",
            Finish::Length => "length",
        }
    }
}
