use std::path::Path;
use std::path::PathBuf;

/// A file path as the command line gave it; only the files and mmap adapters do I/O with it.
#[derive(Debug, PartialEq, Eq)]
pub struct FilePath(PathBuf);

impl FilePath {
    pub fn new(path: PathBuf) -> Self {
        Self(path)
    }

    pub fn as_path(&self) -> &Path {
        &self.0
    }
}
