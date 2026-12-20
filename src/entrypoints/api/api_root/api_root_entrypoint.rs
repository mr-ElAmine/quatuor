use std::sync::Arc;

use crate::application::services::serving::queue::queue_service::QueueService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::app_error_types::PublicKind;
use crate::domain::http::http_types::HttpExchangeInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::server_service_interface::ApiRouteInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::settings::serve_settings_types::ServerSettings;
use crate::entrypoints::api::api_error_code::API_UNKNOWN;
use crate::entrypoints::api::routes::chat::chat_completion::chat_completion_route::ChatCompletionRoute;
use crate::entrypoints::api::routes::models::model_list::model_list_route::ModelListRoute;
use crate::entrypoints::api::routes::system::health::health_route::HealthRoute;
use crate::entrypoints::api::validation::api_schema::{ApiJsonSchema, ErrorSchema};

pub struct ApiRootEntrypoint<'a> {
    routes: [Arc<dyn ApiRouteInterface + 'a>; 3],
    console: &'a dyn ConsoleServiceInterface,
}

impl<'a> ApiRootEntrypoint<'a> {
    const MODEL: &'static str = "qwen4-35b-a3b";
    pub fn new(
        settings: &'a ServerSettings,
        tokenizer: &'a dyn TokenizerServiceInterface,
        clock: &'a dyn ClockServiceInterface,
        jobs: QueueService,
        console: &'a dyn ConsoleServiceInterface,
    ) -> Self {
        Self {
            routes: [
                Arc::new(HealthRoute),
                Arc::new(ModelListRoute::new(Self::MODEL)),
                Arc::new(ChatCompletionRoute::new(Self::MODEL, settings, tokenizer, clock, jobs)),
            ],
            console,
        }
    }

    pub fn handle(&self, exchange: &mut dyn HttpExchangeInterface) {
        if let Err(error) = self.respond(exchange) {
            drop(self.console.err_line(&format!("request: {}", error.report_inline())));
        }
    }

    fn respond(&self, exchange: &mut dyn HttpExchangeInterface) -> Result<(), AppError> {
        let route = self.routes.iter().find(|r| r.method() == exchange.method() && r.path() == exchange.path());
        let result = match route {
            Some(r) => r.handle(exchange),
            None => Err(AppError::new(API_UNKNOWN, "unknown route").public(PublicKind::NotFound)),
        };
        let Err(error) = result else { return Ok(()) };
        let Some(message) = error.public_message() else { return Err(error) };
        let status = match message.kind() {
            PublicKind::InvalidRequest => 400,
            PublicKind::NotFound => 404,
        };
        let json = ApiJsonSchema::encode(&ErrorSchema::new(message.text()))?;
        exchange.respond_json(status, json.as_bytes())
    }
}
