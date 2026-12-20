use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;

/// Files for the rest of the program.
pub trait FilesServiceInterface: Send + Sync {
    /// The bytes of a small file, such as a config.json.
    fn read(&self, path: &FilePath) -> Result<Vec<u8>, AppError>;

    /// Creates the file, or empties it, for buffered writes of lines.
    fn create_writer(&self, path: &FilePath) -> Result<Box<dyn FileWriterServiceInterface>, AppError>;

    /// Appends the line and a newline to the file, creating the file and its parent folders.
    fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError>;
    fn write(&self, path: &FilePath, data: &[u8]) -> Result<(), AppError>;

    /// The paths of the entries of the folder, sorted.
    fn list_sorted(&self, folder: &FilePath) -> Result<Vec<FilePath>, AppError>;
}

/// Lines into one file, kept in a buffer until it fills or `flush` sends them.
pub trait FileWriterServiceInterface: Send {
    /// Writes the line and a newline into the buffer.
    fn write_line(&mut self, line: &str) -> Result<(), AppError>;

    /// Sends the buffered lines to the file.
    fn flush(&mut self) -> Result<(), AppError>;
}
