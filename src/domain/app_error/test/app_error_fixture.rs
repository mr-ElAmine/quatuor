use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::test::error_code_fixture::TEST_CONTEXT;
use crate::test::error_code_fixture::TEST_FAILED;

/// An error whose message is `message` and whose causes are `causes`, outermost first, built through `or_fail`.
pub fn chained(message: &str, causes: &[&str]) -> AppError {
    let outermost = [message];
    let mut texts = causes.iter().rev().chain(outermost.iter());
    let innermost = texts.next().unwrap();
    let mut error = AppError::new(TEST_FAILED, *innermost);
    for text in texts {
        error = Err::<(), AppError>(error).or_fail(TEST_CONTEXT, || (*text).to_owned()).unwrap_err();
    }
    error
}
