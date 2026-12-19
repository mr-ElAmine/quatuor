use std::fs::File;
use std::ops::Range;
use std::path::PathBuf;

use memmap2::Advice;
use memmap2::Mmap;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::files::files_types::MapAdvice;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MappedRegionInfrastructureInterface;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MmapInfrastructureInterface;
use crate::infrastructure::mmap::mmap_error_code::MMAP_ADVICE_FAILED;
use crate::infrastructure::mmap::mmap_error_code::MMAP_OPEN_FAILED;

/// Read-only maps of `memmap2`.
pub struct Memmap2Infrastructure;

/// One read-only map of `memmap2`, with the path of its file for the failure texts.
pub struct Memmap2Region {
    path: PathBuf,
    map: Mmap,
}

impl MmapInfrastructureInterface for Memmap2Infrastructure {
    fn open(&self, path: &FilePath) -> Result<Box<dyn MappedRegionInfrastructureInterface>, AppError> {
        let file = File::open(path.as_path()).or_fail(MMAP_OPEN_FAILED, || format!("cannot open {path}"))?;
        // SAFETY: the map is read-only and private, and the program never writes the files it maps.
        let map = unsafe { Mmap::map(&file) }.or_fail(MMAP_OPEN_FAILED, || format!("cannot map {path}"))?;
        Ok(Box::new(Memmap2Region { path: path.as_path().to_path_buf(), map }))
    }
}

impl MappedRegionInfrastructureInterface for Memmap2Region {
    fn bytes(&self) -> &[u8] {
        &self.map
    }

    fn advise(&self, range: Range<usize>, advice: MapAdvice) -> Result<(), AppError> {
        let advice = match advice {
            MapAdvice::WillNeed => Advice::WillNeed,
        };
        self.map.advise_range(advice, range.start, range.len()).or_fail(MMAP_ADVICE_FAILED, || format!("cannot advise the system on {}", self.path.display()))
    }
}
