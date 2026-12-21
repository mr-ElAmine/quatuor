use crate::application::services::serving::queue::queue_service::EventStream;
use crate::application::services::serving::queue::queue_service::QueueService;
use crate::application::services::text::chat_template::chat_template_service::{ChatTemplateService, ToolDecoder};
use crate::domain::app_error::app_error_extension::PublicExecution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::app_error_types::PublicKind;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod};
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::server_service_interface::ApiRouteInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::serving::serving_types::{Event, Finish};
use crate::domain::settings::serve_settings_types::ServerSettings;
use crate::domain::text::chat_types::{Message, Role};
use crate::entrypoints::api::api_error_code::API_INVALID;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_chunk_schema::ChatCompletionChunkSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_request_schema::ChatCompletionRequestSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_response_schema::ChatCompletionResponseSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_tools_schema::Tools;
use crate::entrypoints::api::validation::api_schema::{ApiJsonSchema, ErrorSchema};

pub struct ChatCompletionRoute<'a> {
    model: &'static str,
    settings: &'a ServerSettings,
    tokenizer: &'a dyn TokenizerServiceInterface,
    clock: &'a dyn ClockServiceInterface,
    jobs: QueueService,
}

struct Prepared {
    prompt: Vec<u32>,
    head: usize,
    limit: usize,
    stream: bool,
    user: Option<String>,
    tools: Tools,
    decoder: Option<ToolDecoder>,
}

impl<'a> ChatCompletionRoute<'a> {
    const MAX_BODY: usize = 8 << 20;
    pub fn new(
        model: &'static str,
        settings: &'a ServerSettings,
        tokenizer: &'a dyn TokenizerServiceInterface,
        clock: &'a dyn ClockServiceInterface,
        jobs: QueueService,
    ) -> Self {
        Self { model, settings, tokenizer, clock, jobs }
    }

    fn prepare(&self, body: &[u8]) -> Result<Prepared, AppError> {
        if body.len() > Self::MAX_BODY {
            return Err(AppError::new(API_INVALID, format!("the body exceeds {} bytes", Self::MAX_BODY)));
        }
        let mut request = ChatCompletionRequestSchema::parse(body)?;
        let user = request.take_user();
        let tools = request.take_tools()?;
        let (mut messages, effort, limit, stream) = request.translate(self.settings.effort(), self.settings.max_tokens())?;
        let decoder = if tools.enabled() {
            if tools.required() {
                messages.insert(0, Message::new(Role::System, "You must call a provided function in this turn."));
            }
            Some(ToolDecoder::new(self.tokenizer, effort, tools.single())?)
        } else {
            None
        };
        let (prompt, head) = ChatTemplateService::conversation(self.tokenizer, &messages, effort, &tools.signatures()?)?;
        Ok(Prepared { prompt, head, limit, stream, user, tools, decoder })
    }

    fn identity(&self) -> (String, u64) {
        (format!("chatcmpl-{:x}", self.clock.unix_nanos()), self.clock.unix_seconds())
    }

    fn respond(&self, exchange: &mut dyn HttpExchangeInterface, events: EventStream, tools: &Tools, stream: bool) -> Result<(), AppError> {
        if stream {
            exchange.stream_start()?;
        }
        let (id, created) = self.identity();
        let mut first = true;
        let mut text = String::new();
        let mut calls = Vec::new();
        for event in events {
            let data = match event {
                Event::Text(piece) => {
                    if !stream {
                        text.push_str(&piece);
                        continue;
                    }
                    ApiJsonSchema::encode(&ChatCompletionChunkSchema::new(self.model, &id, created, Some(&piece), first, None))?
                }
                Event::Call(body) => {
                    let call = match tools.decode_call(&body, &id, calls.len(), stream) {
                        Ok(call) => call,
                        Err(error) => return Self::reject(exchange, stream, error.report_inline()),
                    };
                    calls.push(call);
                    if !stream {
                        continue;
                    }
                    let chunk = ChatCompletionChunkSchema::new(self.model, &id, created, None, first, None);
                    ApiJsonSchema::encode(&chunk.call(&calls[calls.len() - 1]))?
                }
                Event::Error(message) => return Self::reject(exchange, stream, message),
                Event::End(summary) => {
                    let stopped = summary.finish() == Finish::Stop;
                    if stopped && calls.is_empty() && tools.required() {
                        return Self::reject(exchange, stream, String::from("the model did not return a required tool call"));
                    }
                    if !stream {
                        let body = ChatCompletionResponseSchema::new(self.model, &id, created, &text, &summary).calls(&calls, stopped);
                        return exchange.respond_json(200, ApiJsonSchema::encode(&body)?.as_bytes());
                    }
                    let chunk = ChatCompletionChunkSchema::new(self.model, &id, created, None, false, Some(&summary));
                    let last = if stopped && !calls.is_empty() { chunk.finish_calls() } else { chunk };
                    return Self::end(exchange, &ApiJsonSchema::encode(&last)?);
                }
            };
            first = false;
            exchange.stream_chunk(&format!("data: {data}\n\n"))?;
        }
        if stream { exchange.stream_end() } else { Err(EventStream::dropped()) }
    }

    fn reject(exchange: &mut dyn HttpExchangeInterface, stream: bool, message: String) -> Result<(), AppError> {
        if !stream {
            return Err(AppError::new(API_INVALID, message).public(PublicKind::InvalidRequest));
        }
        Self::end(exchange, &ApiJsonSchema::encode(&ErrorSchema::new(&message))?)
    }

    fn end(exchange: &mut dyn HttpExchangeInterface, data: &str) -> Result<(), AppError> {
        exchange.stream_chunk(&format!("data: {data}\n\ndata: [DONE]\n\n"))?;
        exchange.stream_end()
    }
}

impl ApiRouteInterface for ChatCompletionRoute<'_> {
    fn method(&self) -> HttpMethod {
        HttpMethod::Post
    }

    fn path(&self) -> &'static str {
        "/v1/chat/completions"
    }

    fn handle(&self, exchange: &mut dyn HttpExchangeInterface) -> Result<(), AppError> {
        let body = exchange.read_body(Self::MAX_BODY)?;
        let Prepared { prompt, head, limit, stream, user, tools, decoder } = self.prepare(&body).or_public(PublicKind::InvalidRequest)?;
        let events = self.jobs.submit(prompt, head, limit, self.clock.now(), user, decoder)?;
        self.respond(exchange, events, &tools, stream)
    }
}
