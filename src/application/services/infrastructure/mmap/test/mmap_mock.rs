use std::ops::Range;
use std::sync::Arc;
use std::sync::Mutex;

use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::files::files_types::MapAdvice;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MappedRegionInfrastructureInterface;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MmapInfrastructureInterface;
use crate::domain::interface::services::mmap_service_interface::MappedRegionServiceInterface;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

mock! {
    /// The maps of the adapter, for the service's tests: `MockMmapInfrastructure`.
    pub MmapInfrastructure {}

    impl MmapInfrastructureInterface for MmapInfrastructure {
        fn open(&self, path: &FilePath) -> Result<Box<dyn MappedRegionInfrastructureInterface>, AppError>;
    }
}

mock! {
    /// The maps, for their consumers' tests: `MockMmapService`.
    pub MmapService {}

    impl MmapServiceInterface for MmapService {
        fn open(&self, path: &FilePath) -> Result<Box<dyn MappedRegionServiceInterface>, AppError>;
    }
}

/// The advice a `MappedRegionMock` received, kept by the test that reads it.
pub type MappedRegionAdvice = Arc<Mutex<Vec<(Range<usize>, MapAdvice)>>>;

/// A mapped file over bytes in memory, at both ports; it keeps every advice it receives, in order.
pub struct MappedRegionMock {
    bytes: Vec<u8>,
    advice: MappedRegionAdvice,
}

impl MappedRegionMock {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, advice: MappedRegionAdvice::default() }
    }

    pub fn advice(&self) -> MappedRegionAdvice {
        Arc::clone(&self.advice)
    }
}

impl MappedRegionMock {
    fn keep(&self, range: Range<usize>, advice: MapAdvice) -> Result<(), AppError> {
        match self.advice.lock() {
            Ok(mut kept) => {
                kept.push((range, advice));
                Ok(())
            }
            Err(_) => Err(AppError::new(TEST_FAILED, "a test panicked while it held the advice")),
        }
    }
}

impl MappedRegionInfrastructureInterface for MappedRegionMock {
    fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn advise(&self, range: Range<usize>, advice: MapAdvice) -> Result<(), AppError> {
        self.keep(range, advice)
    }
}

impl MappedRegionServiceInterface for MappedRegionMock {
    fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn will_need(&self, range: Range<usize>) -> Result<(), AppError> {
        self.keep(range, MapAdvice::WillNeed)
    }
}
