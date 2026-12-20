use std::path::Path;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;

pub struct JournalService<'a> {
    clock: &'a dyn ClockServiceInterface,
    files: &'a dyn FilesServiceInterface,
}

impl<'a> JournalService<'a> {
    pub fn new(clock: &'a dyn ClockServiceInterface, files: &'a dyn FilesServiceInterface) -> Self {
        Self { clock, files }
    }

    pub fn record(&self, journal: &Path, line: impl FnOnce(u64) -> Result<String, AppError>) -> Result<(), AppError> {
        self.files.append_line(&FilePath::new(journal.to_path_buf()), &line(self.clock.unix_seconds())?)
    }
}
