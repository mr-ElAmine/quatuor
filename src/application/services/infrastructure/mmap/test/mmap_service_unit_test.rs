use std::path::PathBuf;
use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::mmap::mmap_service::MmapService;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MappedRegionMock;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MockMmapInfrastructure;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::files::files_types::MapAdvice;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

fn shard() -> FilePath {
    FilePath::new(PathBuf::from("model/shard.gguf"))
}

#[test]
fn open_gives_the_bytes_of_the_adapter_map_and_its_read_ahead() {
    let region = MappedRegionMock::new(vec![7, 8, 9]);
    let advice = region.advice();
    let mut region = Some(region);
    let mut adapter = MockMmapInfrastructure::new();
    adapter.expect_open().with(eq(shard())).times(1).returning(move |_| Ok(Box::new(region.take().unwrap())));
    let mapped = MmapService::new(Arc::new(adapter)).open(&shard()).unwrap();
    assert_eq!(mapped.bytes(), [7, 8, 9]);
    assert_eq!(mapped.will_need(1..3), Ok(()));
    assert_eq!(*advice.lock().unwrap(), [(1..3, MapAdvice::WillNeed)]);
}

#[test]
fn open_returns_the_adapter_failure() {
    let mut adapter = MockMmapInfrastructure::new();
    adapter.expect_open().with(eq(shard())).times(1).returning(|_| Err(AppError::new(TEST_FAILED, "cannot open model/shard.gguf")));
    let failure = MmapService::new(Arc::new(adapter)).open(&shard()).err();
    assert_eq!(failure, Some(AppError::new(TEST_FAILED, "cannot open model/shard.gguf")));
}
