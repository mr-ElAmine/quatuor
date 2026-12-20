use std::sync::Arc;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::console_infrastructure_interface::ConsoleInfrastructureInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;

/// The human lines of the program, over the console adapter.
pub struct ConsoleService {
    adapter: Arc<dyn ConsoleInfrastructureInterface>,
}

impl ConsoleService {
    pub fn new(adapter: Arc<dyn ConsoleInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl ConsoleServiceInterface for ConsoleService {
    fn err_line(&self, text: &str) -> Result<(), AppError> {
        self.adapter.write_err(&format!("{text}\n"))
    }

    fn out(&self, text: &str) -> Result<(), AppError> {
        self.adapter.write_out(text)
    }

    fn err(&self, text: &str) -> Result<(), AppError> {
        self.adapter.write_err(text)
    }

    fn flush_out(&self) -> Result<(), AppError> {
        self.adapter.flush_out()
    }

    fn out_line(&self, text: &str) -> Result<(), AppError> {
        self.out(&format!("{text}\n"))
    }
}
