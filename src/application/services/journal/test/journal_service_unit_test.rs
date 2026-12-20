use std::path::{Path, PathBuf};

use mockall::predicate::eq;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::journal::journal_service::JournalService;
use crate::application::services::journal::validation::journal_schema::JournalSchema;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn journal_returns_the_write_error_unchanged() {
    let mut files = MockFilesService::new();
    files
        .expect_append_line()
        .with(eq(FilePath::new(PathBuf::from("mesures/journal.jsonl"))), eq(r#"{"unix_time":42,"experiment":"test","result":0}"#))
        .times(1)
        .returning(|_, _| Err(AppError::new(TEST_FAILED, "cannot open mesures/journal.jsonl")));
    let mut clock = MockClockService::new();
    clock.expect_unix_seconds().times(1).return_const(42u64);
    let journal = JournalService::new(&clock, &files);
    let error = journal.record(Path::new("mesures/journal.jsonl"), JournalSchema::entry("test", &0)).unwrap_err();
    assert_eq!(error, AppError::new(TEST_FAILED, "cannot open mesures/journal.jsonl"));
}
