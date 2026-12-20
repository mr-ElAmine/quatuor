//! The HTTP side: an OpenAI-style chat completion API. Each request thread parses the body,
//! renders and tokenizes the conversation, hands a job to the GPU thread and relays its
//! events, as one JSON answer or as server-sent events.
//!
//! Decoding is greedy (speculative verification keeps the target's greedy tokens):
//! `temperature`, `top_p` and the other sampling fields are read and ignored.

use crate::application::services::serving::queue::queue_service::{EventStream, QueueService};
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::legacy::legacy_shim::LegacyResult;
use std::io::{Read, Write};

use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::domain::serving::serving_types::{Event, Finish, Summary};

use crate::domain::text::chat_types::{Effort, Message, Role};
use crate::legacy::text::tokenizer::Tokenizer;

/// Largest request body read, in bytes.
const MAX_BODY: usize = 8 << 20;

#[derive(Deserialize)]
struct ChatRequest {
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

/// What the request threads share.
pub struct Api<'t> {
    pub tokenizer: &'t Tokenizer,
    pub clock: &'t dyn ClockServiceInterface,
    pub model: String,
    pub default_tokens: usize,
    pub effort: Effort,
}

impl Api<'_> {
    /// Answers the requests of `server` until it closes, one thread per request.
    pub fn serve(&self, server: &Server, jobs: &QueueService) {
        std::thread::scope(|scope| {
            for request in server.incoming_requests() {
                let jobs = jobs.clone();
                scope.spawn(move || {
                    if let Err(e) = self.answer(request, &jobs) {
                        eprintln!("request: {e:#}");
                    }
                });
            }
        });
    }

    fn answer(&self, mut request: Request, jobs: &QueueService) -> Result<()> {
        let path = request.url().split('?').next().unwrap_or_default().to_owned();
        match (request.method(), &*path) {
            (Method::Get, "/health") => Ok(request.respond(Response::from_string("ok"))?),
            (Method::Get, "/v1/models") => {
                let body = json!({"object": "list", "data": [{"id": self.model, "object": "model", "owned_by": "local"}]});
                Ok(request.respond(json_response(200, &body))?)
            }
            (Method::Post, "/v1/chat/completions") => {
                let mut body = Vec::new();
                request.as_reader().take(MAX_BODY as u64 + 1).read_to_end(&mut body)?;
                let parsed = if body.len() > MAX_BODY {
                    Err(anyhow!("the body exceeds {MAX_BODY} bytes"))
                } else {
                    serde_json::from_slice::<ChatRequest>(&body).map_err(|e| anyhow!("invalid request: {e}"))
                };
                match parsed.and_then(|chat| self.job(chat)) {
                    Ok((prompt, head, max_tokens, stream)) => {
                        let events = jobs.submit(prompt, head, max_tokens, self.clock.now()).legacy()?;
                        if stream { self.stream(request, events) } else { self.complete(request, events) }
                    }
                    Err(e) => Ok(request.respond(json_response(400, &error_body(&format!("{e:#}"))))?),
                }
            }
            _ => Ok(request.respond(json_response(404, &error_body("unknown route")))?),
        }
    }

    /// The job of a chat request, whether it streams, and where its events arrive.
    fn job(&self, chat: ChatRequest) -> Result<(Vec<u32>, usize, usize, bool)> {
        let messages = chat
            .messages
            .into_iter()
            .map(|m| {
                let role = match &*m.role {
                    "system" | "developer" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "tool" => Role::Tool,
                    other => return Err(anyhow!("unknown role {other:?}")),
                };
                let text = match m.content {
                    Content::Text(text) => text,
                    Content::Parts(parts) => parts.into_iter().map(|p| p.text).collect(),
                };
                Ok(Message::new(role, text))
            })
            .collect::<Result<Vec<_>>>()?;
        let effort = match chat.reasoning_effort.as_deref() {
            None => self.effort,
            Some("none" | "off" | "minimal") => Effort::Off,
            Some("low") => Effort::Low,
            Some("medium" | "high") => Effort::High,
            Some("xhigh") => Effort::XHigh,
            Some(other) => return Err(anyhow!("unknown reasoning_effort {other:?}")),
        };
        let prompt = ChatTemplateService::prompt(self.tokenizer, &messages, effort).legacy()?;
        let head = ChatTemplateService::head(self.tokenizer, &messages, effort).legacy()?;
        let max_tokens = chat.max_completion_tokens.or(chat.max_tokens).unwrap_or(self.default_tokens).max(1);
        Ok((prompt, head, max_tokens, chat.stream))
    }

    /// The whole answer as one JSON object.
    fn complete(&self, request: Request, events: EventStream) -> Result<()> {
        let mut text = String::new();
        for event in events {
            match event {
                Event::Text(piece) => text.push_str(&piece),
                Event::Error(message) => return Ok(request.respond(json_response(400, &error_body(&message)))?),
                Event::End(summary) => {
                    let body = json!({
                        "id": completion_id(),
                        "object": "chat.completion",
                        "created": unix_time(),
                        "model": self.model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_name(summary.finish())}],
                        "usage": usage(&summary),
                    });
                    return Ok(request.respond(json_response(200, &body))?);
                }
            }
        }
        Err(EventStream::dropped()).legacy()
    }

    /// Server-sent events, one HTTP chunk each, written straight to the connection and
    /// flushed one by one (the library's chunked writer would hold them until 8 KB are ready).
    fn stream(&self, request: Request, events: EventStream) -> Result<()> {
        let mut out = request.into_writer();
        out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
        let (id, created) = (completion_id(), unix_time());
        let chunk = |delta: Value, finish: Value, usage: Option<Value>| {
            let mut body = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            });
            if let Some(usage) = usage {
                body["usage"] = usage;
            }
            format!("data: {body}\n\n")
        };
        let mut role = Some(json!({"role": "assistant", "content": ""}));
        for event in events {
            let text = match event {
                Event::Text(piece) => {
                    let mut delta = role.take().unwrap_or_else(|| json!({}));
                    delta["content"] = Value::String(piece);
                    chunk(delta, Value::Null, None)
                }
                Event::Error(message) => format!("data: {}\n\ndata: [DONE]\n\n", error_body(&message)),
                Event::End(summary) => chunk(json!({}), json!(finish_name(summary.finish())), Some(usage(&summary))) + "data: [DONE]\n\n",
            };
            write!(out, "{:x}\r\n{text}\r\n", text.len()).context("the client left")?;
            out.flush()?;
        }
        // The last chunk, empty, ends the body.
        out.write_all(b"0\r\n\r\n")?;
        out.flush()?;
        Ok(())
    }
}

fn json_response(status: u16, body: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    let header = Header::from_bytes("Content-Type", "application/json").expect("a valid header");
    Response::from_data(body.to_string().into_bytes()).with_status_code(status).with_header(header)
}

fn error_body(message: &str) -> Value {
    json!({"error": {"message": message, "type": "invalid_request_error"}})
}

fn finish_name(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

/// The token counts, and the times of the request in seconds (a field of this server).
fn usage(summary: &Summary) -> Value {
    let writing = summary.ended() - summary.first_token();
    json!({
        "prompt_tokens": summary.prompt_tokens(),
        "completion_tokens": summary.completion_tokens(),
        "total_tokens": summary.prompt_tokens() + summary.completion_tokens(),
        "prompt_tokens_details": { "cached_tokens": summary.reused_tokens() },
        "timings": {
            "queued": summary.admitted(),
            "first_token": summary.first_token(),
            "total": summary.ended(),
            "tokens_per_second": if writing > 0.0 { (summary.completion_tokens().saturating_sub(1)) as f64 / writing } else { 0.0 },
        },
    })
}

fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn completion_id() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("chatcmpl-{nanos:x}")
}
