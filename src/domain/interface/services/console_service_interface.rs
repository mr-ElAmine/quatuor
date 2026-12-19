use crate::domain::app_error::app_error_types::AppError;

/// The human lines of the program: it never adds text of its own.
pub trait ConsoleServiceInterface: Send + Sync {
    /// `eprintln!`: the text and a newline on stderr.
    fn err_line(&self, text: &str) -> Result<(), AppError>;
}
