use std::sync::Arc;

use crate::application::services::infrastructure::mmap::mapped_region_service::MappedRegionService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MmapInfrastructureInterface;
use crate::domain::interface::services::mmap_service_interface::MappedRegionServiceInterface;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;

/// Read-only maps for the rest of the program, over the mmap adapter.
pub struct MmapService {
    adapter: Arc<dyn MmapInfrastructureInterface>,
}

impl MmapService {
    pub fn new(adapter: Arc<dyn MmapInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl MmapServiceInterface for MmapService {
    fn open(&self, path: &FilePath) -> Result<Box<dyn MappedRegionServiceInterface>, AppError> {
        Ok(Box::new(MappedRegionService::new(self.adapter.open(path)?)))
    }
}
