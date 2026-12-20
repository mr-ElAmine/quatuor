use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::BufWriter;
use std::io::Write;
use std::path::PathBuf;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FileWriterInfrastructureInterface;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
use crate::infrastructure::files::files_error_code::FILES_READ_FAILED;
use crate::infrastructure::files::files_error_code::FILES_WRITE_FAILED;

/// The file system of `std::fs`.
pub struct StdFsInfrastructure;

/// A file of `std::fs` behind the buffer of `std::io::BufWriter`.
pub struct StdFsWriter {
    path: PathBuf,
    out: BufWriter<File>,
}

impl FilesInfrastructureInterface for StdFsInfrastructure {
    fn write(&self, path: &FilePath, data: &[u8]) -> Result<(), AppError> {
        fs::write(path.as_path(), data).or_fail(FILES_WRITE_FAILED, || format!("cannot write {path}"))
    }

    fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError> {
        let path = path.as_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).or_fail(FILES_WRITE_FAILED, || format!("cannot create {}", parent.display()))?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(path).or_fail(FILES_WRITE_FAILED, || format!("cannot open {}", path.display()))?;
        writeln!(file, "{line}").or_fail(FILES_WRITE_FAILED, || format!("cannot write {}", path.display()))
    }

    fn create_writer(&self, path: &FilePath) -> Result<Box<dyn FileWriterInfrastructureInterface>, AppError> {
        let path = path.as_path().to_path_buf();
        let file = File::create(&path).or_fail(FILES_WRITE_FAILED, || format!("cannot create {}", path.display()))?;
        Ok(Box::new(StdFsWriter { path, out: BufWriter::new(file) }))
    }

    fn list_sorted(&self, folder: &FilePath) -> Result<Vec<FilePath>, AppError> {
        let entries = fs::read_dir(folder.as_path()).or_fail(FILES_READ_FAILED, || format!("cannot list {folder}"))?;
        // An entry that cannot be read is left out, as V1's listing of the shards did.
        let mut paths: Vec<PathBuf> = entries.filter_map(|entry| entry.ok().map(|entry| entry.path())).collect();
        paths.sort();
        Ok(paths.into_iter().map(FilePath::new).collect())
    }

    fn read(&self, path: &FilePath) -> Result<Vec<u8>, AppError> {
        fs::read(path.as_path()).or_fail(FILES_READ_FAILED, || format!("cannot read {path}"))
    }
}

impl FileWriterInfrastructureInterface for StdFsWriter {
    fn write_line(&mut self, line: &str) -> Result<(), AppError> {
        writeln!(self.out, "{line}").or_fail(FILES_WRITE_FAILED, || format!("cannot write {}", self.path.display()))
    }

    fn flush(&mut self) -> Result<(), AppError> {
        self.out.flush().or_fail(FILES_WRITE_FAILED, || format!("cannot write {}", self.path.display()))
    }
}
