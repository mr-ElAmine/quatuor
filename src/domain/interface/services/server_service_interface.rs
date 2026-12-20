use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod, RequestHandler, ServerWork};

pub trait ApiRouteInterface: Send + Sync {
    fn method(&self) -> HttpMethod;
    fn path(&self) -> &'static str;
    fn handle(&self, exchange: &mut dyn HttpExchangeInterface) -> Result<(), AppError>;
}

pub trait ServerServiceInterface: Send + Sync {
    fn serve(&self, port: u16, on_ready: ServerWork<'_>, handle: &RequestHandler<'_>, scheduler: ServerWork<'_>) -> Result<(), AppError>;
}
