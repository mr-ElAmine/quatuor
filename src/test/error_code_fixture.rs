use crate::domain::app_error::error_codes_macro::error_codes;

// The codes of the scripted failures: no production owner fails in a test of another owner.
error_codes! { TEST_FAILED, TEST_CONTEXT }
