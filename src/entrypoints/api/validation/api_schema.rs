use serde::Serialize;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::entrypoints::api::api_error_code::API_ENCODE;

pub struct ApiJsonSchema<'a, T: Serialize>(&'a T);

impl<'a, T: Serialize> ApiJsonSchema<'a, T> {
    pub fn encode(value: &'a T) -> Result<String, AppError> {
        let schema = Self(value);
        serde_json::to_string(schema.0).or_fail(API_ENCODE, || String::from("cannot encode response"))
    }
}

#[derive(Serialize)]
pub struct ErrorSchema<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    message: &'a str,
    r#type: &'static str,
}

impl<'a> ErrorSchema<'a> {
    pub fn new(message: &'a str) -> Self {
        Self { error: ErrorBody { message, r#type: "invalid_request_error" } }
    }
}
