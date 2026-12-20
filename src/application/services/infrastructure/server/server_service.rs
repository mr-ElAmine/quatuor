use std::sync::Arc;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{RequestHandler, ServerWork};
use crate::domain::interface::infrastructure::server_infrastructure_interface::ServerInfrastructureInterface;
use crate::domain::interface::services::server_service_interface::ServerServiceInterface;

pub struct ServerService {
    adapter: Arc<dyn ServerInfrastructureInterface>,
}

impl ServerService {
    pub fn new(adapter: Arc<dyn ServerInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl ServerServiceInterface for ServerService {
    fn serve(&self, port: u16, on_ready: ServerWork<'_>, handle: &RequestHandler<'_>, scheduler: ServerWork<'_>) -> Result<(), AppError> {
        self.adapter.serve(port, on_ready, handle, scheduler)
    }
}
