use std::io;
use std::io::Write;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::console_infrastructure_interface::ConsoleInfrastructureInterface;
use crate::infrastructure::console::console_error_code::CONSOLE_WRITE_FAILED;

/// The standard streams of `std::io`.
pub struct StdIoInfrastructure;

impl ConsoleInfrastructureInterface for StdIoInfrastructure {
    fn write_err(&self, text: &str) -> Result<(), AppError> {
        io::stderr().lock().write_all(text.as_bytes()).or_fail(CONSOLE_WRITE_FAILED, || String::from("cannot write to stderr"))
    }

    fn write_out(&self, text: &str) -> Result<(), AppError> {
        io::stdout().lock().write_all(text.as_bytes()).or_fail(CONSOLE_WRITE_FAILED, || String::from("cannot write to stdout"))
    }

    fn flush_out(&self) -> Result<(), AppError> {
        io::stdout().lock().flush().or_fail(CONSOLE_WRITE_FAILED, || String::from("cannot flush stdout"))
    }
}
