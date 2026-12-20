use crate::domain::app_error::error_code_types::ErrorCode;
use crate::entrypoints::api::api_error_code;
use crate::entrypoints::cli::agree::agree_error_code;
use crate::entrypoints::cli::serve::serve_error_code;

pub const OWNERS: &[&[ErrorCode]] = &[agree_error_code::ALL, api_error_code::ALL, serve_error_code::ALL];
