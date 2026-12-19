use std::ops::Range;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::MapAdvice;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MappedRegionInfrastructureInterface;
use crate::domain::interface::services::mmap_service_interface::MappedRegionServiceInterface;

/// One read-only map of a whole file, over the mmap adapter's map.
pub struct MappedRegionService {
    adapter: Box<dyn MappedRegionInfrastructureInterface>,
}

impl MappedRegionService {
    pub fn new(adapter: Box<dyn MappedRegionInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl MappedRegionServiceInterface for MappedRegionService {
    fn bytes(&self) -> &[u8] {
        self.adapter.bytes()
    }

    fn will_need(&self, range: Range<usize>) -> Result<(), AppError> {
        self.adapter.advise(range, MapAdvice::WillNeed)
    }
}
