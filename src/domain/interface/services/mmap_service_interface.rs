use std::ops::Range;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;

/// Read-only maps of the model files for the rest of the program: a model file is mapped, never read.
pub trait MmapServiceInterface: Send + Sync {
    /// Opens the file and maps all of it, read-only.
    fn open(&self, path: &FilePath) -> Result<Box<dyn MappedRegionServiceInterface>, AppError>;
}

/// The read-only map of one whole file.
pub trait MappedRegionServiceInterface: Send + Sync {
    /// The bytes of the file.
    fn bytes(&self) -> &[u8];

    /// Asks the system to start reading `range` without waiting, so that the reads of scattered rows overlap.
    fn will_need(&self, range: Range<usize>) -> Result<(), AppError>;
}
