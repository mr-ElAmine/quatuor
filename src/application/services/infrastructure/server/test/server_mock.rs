use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{RequestHandler, ServerWork};
use crate::domain::interface::infrastructure::server_infrastructure_interface::ServerInfrastructureInterface;
use crate::domain::interface::services::server_service_interface::ServerServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

pub struct ServerMock;

impl ServerServiceInterface for ServerMock {
    fn serve(&self, _port: u16, ready: ServerWork<'_>, _handler: &RequestHandler<'_>, work: ServerWork<'_>) -> Result<(), AppError> {
        ready()?;
        work()
    }
}

pub struct FailingServerMock;

impl ServerInfrastructureInterface for FailingServerMock {
    fn serve(&self, _port: u16, _ready: ServerWork<'_>, _handler: &RequestHandler<'_>, _work: ServerWork<'_>) -> Result<(), AppError> {
        Err(AppError::new(TEST_FAILED, "bind failed"))
    }
}
