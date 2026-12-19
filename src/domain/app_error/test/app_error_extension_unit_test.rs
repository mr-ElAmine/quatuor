use std::error::Error;
use std::fmt;
use std::io;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::test::app_error_fixture::chained;
use crate::test::error_code_fixture::TEST_CONTEXT;
use crate::test::error_code_fixture::TEST_FAILED;

/// A foreign error with a source, as a library returns.
#[derive(Debug)]
struct Outer(io::Error);

impl fmt::Display for Outer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("cannot parse the header")
    }
}

impl Error for Outer {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.0)
    }
}

#[test]
fn success_passes_through_without_building_the_message() {
    assert_eq!(Ok::<u8, io::Error>(7).or_fail(TEST_FAILED, || panic!("the message of a success")), Ok(7));
    assert_eq!(Ok::<u8, AppError>(7).or_fail(TEST_FAILED, || panic!("the message of a success")), Ok(7));
    assert_eq!(Some(7).or_fail(TEST_FAILED, || panic!("the message of a success")), Ok(7));
}

#[test]
fn a_foreign_error_and_its_sources_become_the_causes() {
    let error = Err::<(), Outer>(Outer(io::ErrorKind::UnexpectedEof.into())).or_fail(TEST_FAILED, || String::from("invalid GGUF file")).unwrap_err();
    assert_eq!(error.code(), TEST_FAILED);
    assert_eq!(error.report_inline(), "invalid GGUF file: cannot parse the header: unexpected end of file");
}

#[test]
fn context_over_an_app_error_keeps_its_chain_under_the_new_code() {
    let error = Err::<(), AppError>(chained("cannot open", &["os error"])).or_fail(TEST_CONTEXT, || String::from("cannot load")).unwrap_err();
    assert_eq!(error.code(), TEST_CONTEXT);
    assert_eq!(error, chained("cannot load", &["cannot open", "os error"]));
}

#[test]
fn an_empty_option_has_no_cause() {
    let error = None::<u8>.or_fail(TEST_FAILED, || String::from("no tensor named token_embd.weight")).unwrap_err();
    assert_eq!(error, AppError::new(TEST_FAILED, "no tensor named token_embd.weight"));
}
