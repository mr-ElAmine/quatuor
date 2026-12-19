use std::sync::Arc;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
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
    fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError> {
        self.adapter.append_line(path, line)
    }
}
