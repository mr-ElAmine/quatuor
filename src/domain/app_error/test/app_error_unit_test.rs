use std::fs;
use std::io;

use rstest::rstest;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::test::app_error_fixture::chained;
use crate::test::error_code_fixture::TEST_FAILED;

/// The stderr part of a committed V1 error case (`command:`, `exit:`, then `stderr:` and the bytes).
fn v1_stderr(case: &str) -> String {
    let golden = fs::read_to_string(format!("tests/cli/v1/errors/{case}.txt")).unwrap();
    let (_, stderr) = golden.split_once("stderr:\n").unwrap();
    stderr.to_owned()
}

/// The `No such file or directory (os error 2)` that V1 printed under its context.
fn not_found() -> Result<(), io::Error> {
    Err(io::Error::from_raw_os_error(2))
}

#[rstest]
#[case::missing_model_folder("missing-model-folder", not_found().or_fail(TEST_FAILED, || String::from("cannot list missing-model")))]
#[case::draft_config_missing("draft-config-missing", not_found().or_fail(TEST_FAILED, || String::from("cannot read draft/config.json")))]
#[case::serve_slots_0("serve-slots-0", Err(AppError::new(TEST_FAILED, "--slots runs from 1 to 16")))]
#[case::serve_slots_17("serve-slots-17", Err(AppError::new(TEST_FAILED, "--slots runs from 1 to 16")))]
#[case::truncated_gguf(
    "truncated-gguf",
    Err::<(), io::Error>(io::ErrorKind::UnexpectedEof.into())
        .or_fail(TEST_FAILED, || String::from("invalid GGUF file tests/fixtures/gguf-truncated/truncated.gguf"))
)]
fn report_block_prints_v1_stderr(#[case] case: &str, #[case] result: Result<(), AppError>) {
    assert_eq!(format!("{}\n", result.unwrap_err().report_block()), v1_stderr(case));
}

#[rstest]
#[case::no_cause(&[], "Error: top")]
#[case::one_cause(&["inner"], "Error: top\n\nCaused by:\n    inner")]
#[case::two_causes(&["middle", "inner"], "Error: top\n\nCaused by:\n    0: middle\n    1: inner")]
#[case::one_cause_on_two_lines(&["first\nsecond"], "Error: top\n\nCaused by:\n    first\n    second")]
#[case::numbered_cause_on_two_lines(&["verify\nthis", "inner"], "Error: top\n\nCaused by:\n    0: verify\n       this\n    1: inner")]
#[case::trailing_newline(&["line\n"], "Error: top\n\nCaused by:\n    line\n    ")]
#[case::twelve_causes(
    &["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11\nmore"],
    "Error: top\n\nCaused by:\n    0: c0\n    1: c1\n    2: c2\n    3: c3\n    4: c4\n    5: c5\n    6: c6\n    7: c7\n    8: c8\n    9: c9\n   10: c10\n   11: c11\n       more"
)]
fn report_block_follows_anyhow_debug(#[case] causes: &[&str], #[case] expected: &str) {
    assert_eq!(chained("top", causes).report_block(), expected);
}

#[rstest]
#[case::no_cause(&[], "top")]
#[case::one_cause(&["inner"], "top: inner")]
#[case::two_causes(&["middle", "inner"], "top: middle: inner")]
fn report_inline_follows_anyhow_alternate_display(#[case] causes: &[&str], #[case] expected: &str) {
    assert_eq!(chained("top", causes).report_inline(), expected);
}

#[test]
fn a_message_on_two_lines_is_printed_as_is() {
    assert_eq!(AppError::new(TEST_FAILED, "first\nsecond").report_block(), "Error: first\nsecond");
}

#[test]
fn new_keeps_its_code() {
    assert_eq!(AppError::new(TEST_FAILED, "text").code(), TEST_FAILED);
}
