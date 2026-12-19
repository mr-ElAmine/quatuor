use mockall::predicate::eq;

use crate::application::services::infrastructure::files::file_writer_service::FileWriterService;
use crate::application::services::infrastructure::files::test::files_mock::MockFileWriterInfrastructure;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::files_service_interface::FileWriterServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn write_line_and_flush_go_to_the_adapter_writer() {
    let mut adapter = MockFileWriterInfrastructure::new();
    adapter.expect_write_line().with(eq("{\"cb\":0,\"event\":\"send\"}")).times(1).returning(|_| Ok(()));
    adapter.expect_flush().times(1).returning(|| Ok(()));
    let mut writer = FileWriterService::new(Box::new(adapter));
    assert_eq!(writer.write_line("{\"cb\":0,\"event\":\"send\"}"), Ok(()));
    assert_eq!(writer.flush(), Ok(()));
}

#[test]
fn a_failed_write_returns_the_adapter_failure() {
    let mut adapter = MockFileWriterInfrastructure::new();
    adapter.expect_write_line().with(eq("line")).times(1).returning(|_| Err(AppError::new(TEST_FAILED, "cannot write record.jsonl")));
    let mut writer = FileWriterService::new(Box::new(adapter));
    assert_eq!(writer.write_line("line"), Err(AppError::new(TEST_FAILED, "cannot write record.jsonl")));
}
