use std::sync::Arc;
use std::sync::Mutex;

use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FileWriterInfrastructureInterface;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
use crate::domain::interface::services::files_service_interface::FileWriterServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;

mock! {
    /// The file system, for the service's tests: `MockFilesInfrastructure`.
    pub FilesInfrastructure {}

    impl FilesInfrastructureInterface for FilesInfrastructure {
        fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError>;
fn write(&self, path: &FilePath, data: &[u8]) -> Result<(), AppError>;
        fn create_writer(&self, path: &FilePath) -> Result<Box<dyn FileWriterInfrastructureInterface>, AppError>;
        fn list_sorted(&self, folder: &FilePath) -> Result<Vec<FilePath>, AppError>;
        fn read(&self, path: &FilePath) -> Result<Vec<u8>, AppError>;
    }
}

mock! {
    /// The adapter's writer, for the writer service's tests: `MockFileWriterInfrastructure`.
    pub FileWriterInfrastructure {}

    impl FileWriterInfrastructureInterface for FileWriterInfrastructure {
        fn write_line(&mut self, line: &str) -> Result<(), AppError>;
        fn flush(&mut self) -> Result<(), AppError>;
    }
}

mock! {
    /// The files, for their consumers' tests: `MockFilesService`.
    pub FilesService {}

    impl FilesServiceInterface for FilesService {
        fn read(&self, path: &FilePath) -> Result<Vec<u8>, AppError>;
        fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError>;
fn write(&self, path: &FilePath, data: &[u8]) -> Result<(), AppError>;
        fn create_writer(&self, path: &FilePath) -> Result<Box<dyn FileWriterServiceInterface>, AppError>;
        fn list_sorted(&self, folder: &FilePath) -> Result<Vec<FilePath>, AppError>;
    }
}

/// One call that a `FileWriterMock` received.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileWriterCall {
    Line(String),
    Flush,
}

/// The calls of a `FileWriterMock`, kept by the test that reads them.
pub type FileWriterCalls = Arc<Mutex<Vec<FileWriterCall>>>;

/// An in-memory writer for its consumers' tests: it keeps every line and every flush, in order.
pub struct FileWriterMock {
    calls: FileWriterCalls,
}

impl FileWriterMock {
    pub fn new(calls: FileWriterCalls) -> Self {
        Self { calls }
    }

    fn record(&self, call: FileWriterCall) {
        self.calls.lock().unwrap().push(call);
    }
}

impl FileWriterServiceInterface for FileWriterMock {
    fn write_line(&mut self, line: &str) -> Result<(), AppError> {
        self.record(FileWriterCall::Line(line.to_owned()));
        Ok(())
    }

    fn flush(&mut self) -> Result<(), AppError> {
        self.record(FileWriterCall::Flush);
        Ok(())
    }
}
