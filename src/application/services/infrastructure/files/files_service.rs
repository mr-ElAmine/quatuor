use std::sync::Arc;

use crate::application::services::infrastructure::files::file_writer_service::FileWriterService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
use crate::domain::interface::services::files_service_interface::FileWriterServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;

/// Files for the rest of the program, over the files adapter.
pub struct FilesService {
    adapter: Arc<dyn FilesInfrastructureInterface>,
}

impl FilesService {
    pub fn new(adapter: Arc<dyn FilesInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl FilesServiceInterface for FilesService {
    fn write(&self, path: &FilePath, data: &[u8]) -> Result<(), AppError> {
        self.adapter.write(path, data)
    }

    fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError> {
        self.adapter.append_line(path, line)
    }

    fn create_writer(&self, path: &FilePath) -> Result<Box<dyn FileWriterServiceInterface>, AppError> {
        Ok(Box::new(FileWriterService::new(self.adapter.create_writer(path)?)))
    }

    fn list_sorted(&self, folder: &FilePath) -> Result<Vec<FilePath>, AppError> {
        self.adapter.list_sorted(folder)
    }

    fn read(&self, path: &FilePath) -> Result<Vec<u8>, AppError> {
        self.adapter.read(path)
    }
}
