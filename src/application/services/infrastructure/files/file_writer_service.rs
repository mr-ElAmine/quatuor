use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FileWriterInfrastructureInterface;
use crate::domain::interface::services::files_service_interface::FileWriterServiceInterface;

/// Buffered lines into one file, over the files adapter's writer.
pub struct FileWriterService {
    adapter: Box<dyn FileWriterInfrastructureInterface>,
}

impl FileWriterService {
    pub fn new(adapter: Box<dyn FileWriterInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl FileWriterServiceInterface for FileWriterService {
    fn write_line(&mut self, line: &str) -> Result<(), AppError> {
        self.adapter.write_line(line)
    }

    fn flush(&mut self) -> Result<(), AppError> {
        self.adapter.flush()
    }
}
