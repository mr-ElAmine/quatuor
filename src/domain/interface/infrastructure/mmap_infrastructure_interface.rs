use std::ops::Range;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::files::files_types::MapAdvice;

/// Read-only memory maps of whole files.
pub trait MmapInfrastructureInterface: Send + Sync {
    /// Opens the file and maps all of it, read-only.
    fn open(&self, path: &FilePath) -> Result<Box<dyn MappedRegionInfrastructureInterface>, AppError>;
}

/// The read-only map of one whole file.
pub trait MappedRegionInfrastructureInterface: Send + Sync {
    /// The bytes of the file.
    fn bytes(&self) -> &[u8];

    /// Tells the system how the bytes of `range` will be read.
    fn advise(&self, range: Range<usize>, advice: MapAdvice) -> Result<(), AppError>;
}
