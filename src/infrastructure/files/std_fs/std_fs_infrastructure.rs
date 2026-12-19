use std::fs;
use std::fs::OpenOptions;
use std::io::Write;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
use crate::infrastructure::files::files_error_code::FILES_WRITE_FAILED;

/// The file system of `std::fs`.
pub struct StdFsInfrastructure;

impl FilesInfrastructureInterface for StdFsInfrastructure {
    fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError> {
        let path = path.as_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).or_fail(FILES_WRITE_FAILED, || format!("cannot create {}", parent.display()))?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(path).or_fail(FILES_WRITE_FAILED, || format!("cannot open {}", path.display()))?;
        writeln!(file, "{line}").or_fail(FILES_WRITE_FAILED, || format!("cannot write {}", path.display()))
    }
}
