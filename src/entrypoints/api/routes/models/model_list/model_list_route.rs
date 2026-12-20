use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod};
use crate::domain::interface::services::server_service_interface::ApiRouteInterface;
use crate::entrypoints::api::routes::models::model_list::validation::model_list_schema::ModelListSchema;
use crate::entrypoints::api::validation::api_schema::ApiJsonSchema;

pub struct ModelListRoute {
    model: &'static str,
}

impl ModelListRoute {
    pub fn new(model: &'static str) -> Self {
        Self { model }
    }
}

impl ApiRouteInterface for ModelListRoute {
    fn method(&self) -> HttpMethod {
        HttpMethod::Get
    }

    fn path(&self) -> &'static str {
        "/v1/models"
    }

    fn handle(&self, exchange: &mut dyn HttpExchangeInterface) -> Result<(), AppError> {
        exchange.respond_json(200, ApiJsonSchema::encode(&ModelListSchema::new(self.model))?.as_bytes())
    }
}
