use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{RequestHandler, ServerWork};

pub trait ServerInfrastructureInterface: Send + Sync {
    fn serve(&self, port: u16, ready: ServerWork<'_>, handler: &RequestHandler<'_>, work: ServerWork<'_>) -> Result<(), AppError>;
}
