use std::io;
use std::path::Path;
use std::sync::Arc;

use std::path::PathBuf;

use anyhow::Context;
use anyhow::anyhow;
use mockall::predicate::eq;
use rstest::rstest;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufService;
use crate::application::services::infrastructure::parallel::test::parallel_mock::MockParallelService;
use crate::application::services::infrastructure::tensor_file::test::tensor_file_mock::MockTensorFileService;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::legacy::legacy_error_code::LEGACY_FAILED;
use crate::legacy::legacy_shim::LegacyShim;
use crate::test::error_code_fixture::TEST_FAILED;

/// A shim over these clock and files mocks; its model tools expect no call.
fn shim(clock: MockClockService, files: MockFilesService) -> LegacyShim {
    LegacyShim::new(
        Arc::new(clock),
        Arc::new(files),
        Arc::new(MockGgufService::new()),
        Arc::new(MockTensorFileService::new()),
        ModelConfigService::new(Arc::new(MockGgufService::new())),
        WeightsService::new(Arc::new(MockParallelService::new())),
    )
}

fn not_found(context: &str) -> anyhow::Error {
    Err::<(), io::Error>(io::Error::from_raw_os_error(2)).context(context.to_owned()).unwrap_err()
}

#[rstest]
#[case::no_cause(anyhow!("--slots runs from 1 to 16"))]
#[case::io_cause(not_found("cannot list missing-model"))]
#[case::three_levels(anyhow!("innermost").context("middle").context("outer"))]
#[case::multi_line_causes(anyhow!("last\nline").context("first\nline").context("outer"))]
#[case::twelve_causes((1..12).fold(anyhow!("c11\nmore"), |error, level| error.context(format!("c{}", 11 - level))).context("top"))]
fn convert_keeps_anyhow_chain_and_report(#[case] error: anyhow::Error) {
    let block = format!("Error: {error:?}");
    let inline = format!("{error:#}");
    let converted = LegacyShim::convert(Err(error)).unwrap_err();
    assert_eq!(converted.code(), LEGACY_FAILED);
    assert_eq!(converted.report_block(), block);
    assert_eq!(converted.report_inline(), inline);
}

#[test]
fn convert_passes_success_through() {
    assert_eq!(LegacyShim::convert(Ok(())), Ok(()));
}

#[test]
fn an_app_error_crosses_v1_code_and_comes_back_unchanged() {
    let mut files = MockFilesService::new();
    files
        .expect_append_line()
        .with(eq(FilePath::new(PathBuf::from("mesures/journal.jsonl"))), eq("{}"))
        .times(1)
        .returning(|_, _| Err(AppError::new(TEST_FAILED, "cannot open mesures/journal.jsonl")));
    let shim = shim(MockClockService::new(), files);
    let error = shim.append_line(Path::new("mesures/journal.jsonl"), "{}").unwrap_err();
    assert_eq!(format!("{error:#}"), "cannot open mesures/journal.jsonl");
    assert_eq!(LegacyShim::convert(Err(error)), Err(AppError::new(TEST_FAILED, "cannot open mesures/journal.jsonl")));
}

#[test]
fn unix_seconds_reads_the_clock_service_once() {
    let mut clock = MockClockService::new();
    clock.expect_unix_seconds().times(1).return_const(1_766_102_400_u64);
    assert_eq!(shim(clock, MockFilesService::new()).unix_seconds(), 1_766_102_400);
}
