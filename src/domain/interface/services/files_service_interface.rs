use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;

/// Files for the rest of the program.
pub trait FilesServiceInterface: Send + Sync {
    /// Appends the line and a newline to the file, creating the file and its parent folders.
    fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError>;
}
