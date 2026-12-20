use std::fmt;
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

    /// The path of the entry `name` of this folder.
    pub fn join(&self, name: &str) -> Self {
        Self(self.0.join(name))
    }

    /// Whether the file name ends with `.` and this extension.
    pub fn has_extension(&self, extension: &str) -> bool {
        self.0.extension().is_some_and(|found| found == extension)
    }
}

/// The path as V1 printed it in its messages (`Path::display`).
impl fmt::Display for FilePath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.display().fmt(formatter)
    }
}

/// How the bytes of a mapped range will be read, for the system's read-ahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapAdvice {
    /// The pages will be read soon: the system starts reading them without waiting.
    WillNeed,
}
