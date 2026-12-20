use std::path::PathBuf;
use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::files::files_service::FilesService;
use crate::application::services::infrastructure::files::test::files_mock::MockFileWriterInfrastructure;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesInfrastructure;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

fn journal() -> FilePath {
    FilePath::new(PathBuf::from("mesures/journal.jsonl"))
}

#[test]
fn append_line_hands_the_path_and_the_line_to_the_adapter() {
    let mut adapter = MockFilesInfrastructure::new();
    adapter.expect_append_line().with(eq(journal()), eq("{\"a\":1}")).times(1).returning(|_, _| Ok(()));
    assert_eq!(FilesService::new(Arc::new(adapter)).append_line(&journal(), "{\"a\":1}"), Ok(()));
}

#[test]
fn append_line_returns_the_adapter_failure() {
    let mut adapter = MockFilesInfrastructure::new();
    adapter
        .expect_append_line()
        .with(eq(journal()), eq("line"))
        .times(1)
        .returning(|_, _| Err(AppError::new(TEST_FAILED, "cannot open mesures/journal.jsonl")));
    assert_eq!(FilesService::new(Arc::new(adapter)).append_line(&journal(), "line"), Err(AppError::new(TEST_FAILED, "cannot open mesures/journal.jsonl")));
}

#[test]
fn create_writer_wraps_the_adapter_writer_of_the_path() {
    let mut adapter = MockFilesInfrastructure::new();
    adapter.expect_create_writer().with(eq(journal())).times(1).returning(|_| {
        let mut writer = MockFileWriterInfrastructure::new();
        writer.expect_write_line().with(eq("line")).times(1).returning(|_| Ok(()));
        Ok(Box::new(writer))
    });
    let mut writer = FilesService::new(Arc::new(adapter)).create_writer(&journal()).unwrap();
    assert_eq!(writer.write_line("line"), Ok(()));
}

#[test]
fn create_writer_returns_the_adapter_failure() {
    let mut adapter = MockFilesInfrastructure::new();
    adapter.expect_create_writer().with(eq(journal())).times(1).returning(|_| Err(AppError::new(TEST_FAILED, "cannot create mesures/journal.jsonl")));
    let failure = FilesService::new(Arc::new(adapter)).create_writer(&journal()).err();
    assert_eq!(failure, Some(AppError::new(TEST_FAILED, "cannot create mesures/journal.jsonl")));
}

#[test]
fn read_gives_the_adapter_s_bytes_of_the_path() {
    let mut adapter = MockFilesInfrastructure::new();
    adapter.expect_read().with(eq(journal())).times(1).returning(|_| Ok(b"{}".to_vec()));
    assert_eq!(FilesService::new(Arc::new(adapter)).read(&journal()), Ok(b"{}".to_vec()));
}
