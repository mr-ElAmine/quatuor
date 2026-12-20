use crate::application::services::serving::queue::queue_service::EventStream;
use crate::application::services::serving::queue::queue_service::QueueService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::app_error::app_error_extension::PublicExecution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::app_error_types::PublicKind;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod};
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::server_service_interface::ApiRouteInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::serving::serving_types::Event;
use crate::domain::settings::serve_settings_types::ServerSettings;
use crate::entrypoints::api::api_error_code::API_INVALID;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_chunk_schema::ChatCompletionChunkSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_request_schema::ChatCompletionRequestSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_response_schema::ChatCompletionResponseSchema;
use crate::entrypoints::api::validation::api_schema::{ApiJsonSchema, ErrorSchema};

pub struct ChatCompletionRoute<'a> {
    model: &'static str,
    settings: &'a ServerSettings,
    tokenizer: &'a dyn TokenizerServiceInterface,
    clock: &'a dyn ClockServiceInterface,
    jobs: QueueService,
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

    fn prepare(&self, body: &[u8]) -> Result<(Vec<u32>, usize, usize, bool), AppError> {
        if body.len() > Self::MAX_BODY {
            return Err(AppError::new(API_INVALID, format!("the body exceeds {} bytes", Self::MAX_BODY)));
        }
        let (messages, effort, limit, stream) = ChatCompletionRequestSchema::parse(body)?.translate(self.settings.effort(), self.settings.max_tokens())?;
        let prompt = ChatTemplateService::prompt(self.tokenizer, &messages, effort)?;
        let head = ChatTemplateService::head(self.tokenizer, &messages, effort)?;
        Ok((prompt, head, limit, stream))
    }

    fn identity(&self) -> (String, u64) {
        (format!("chatcmpl-{:x}", self.clock.unix_nanos()), self.clock.unix_seconds())
    }

    fn complete(&self, exchange: &mut dyn HttpExchangeInterface, events: EventStream) -> Result<(), AppError> {
        let mut text = String::new();
        for event in events {
            match event {
                Event::Text(piece) => text.push_str(&piece),
                Event::Error(message) => return Err(AppError::new(API_INVALID, message).public(PublicKind::InvalidRequest)),
                Event::End(summary) => {
                    let (id, created) = self.identity();
                    let body = ChatCompletionResponseSchema::new(self.model, &id, created, &text, &summary);
                    return exchange.respond_json(200, ApiJsonSchema::encode(&body)?.as_bytes());
                }
            }
        }
        Err(EventStream::dropped())
    }

    fn stream(&self, exchange: &mut dyn HttpExchangeInterface, events: EventStream) -> Result<(), AppError> {
        exchange.stream_start()?;
        let (id, created) = self.identity();
        let mut first = true;
        for event in events {
            let (data, done) = match event {
                Event::Text(piece) => {
                    let chunk = ChatCompletionChunkSchema::new(self.model, &id, created, Some(&piece), first, None);
                    first = false;
                    (ApiJsonSchema::encode(&chunk)?, false)
                }
                Event::Error(message) => (ApiJsonSchema::encode(&ErrorSchema::new(&message))?, true),
                Event::End(summary) => {
                    let chunk = ChatCompletionChunkSchema::new(self.model, &id, created, None, false, Some(&summary));
                    (ApiJsonSchema::encode(&chunk)?, true)
                }
            };
            let tail = if done { "data: [DONE]\n\n" } else { "" };
            exchange.stream_chunk(&format!("data: {data}\n\n{tail}"))?;
        }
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
        let (prompt, head, limit, stream) = self.prepare(&body).or_public(PublicKind::InvalidRequest)?;
        let events = self.jobs.submit(prompt, head, limit, self.clock.now())?;
        if stream { self.stream(exchange, events) } else { self.complete(exchange, events) }
    }
}
