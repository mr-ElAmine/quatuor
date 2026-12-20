use crate::domain::app_error::app_error_types::AppError;

/// The standard streams.
pub trait ConsoleInfrastructureInterface: Send + Sync {
    /// Writes the text to stderr as is.
    fn write_out(&self, text: &str) -> Result<(), AppError>;
    fn flush_out(&self) -> Result<(), AppError>;
    fn write_err(&self, text: &str) -> Result<(), AppError>;
}
