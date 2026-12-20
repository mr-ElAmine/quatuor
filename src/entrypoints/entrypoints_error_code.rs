use crate::domain::app_error::error_code_types::ErrorCode;
use crate::entrypoints::cli::serve::serve_error_code;
pub const OWNERS: &[&[ErrorCode]] = &[serve_error_code::ALL];
