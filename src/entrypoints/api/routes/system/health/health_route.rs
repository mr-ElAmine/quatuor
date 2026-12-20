use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod};
use crate::domain::interface::services::server_service_interface::ApiRouteInterface;

pub struct HealthRoute;

impl ApiRouteInterface for HealthRoute {
    fn method(&self) -> HttpMethod {
        HttpMethod::Get
    }

    fn path(&self) -> &'static str {
        "/health"
    }

    fn handle(&self, exchange: &mut dyn HttpExchangeInterface) -> Result<(), AppError> {
        exchange.respond_text("ok")
    }
}
