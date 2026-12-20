use serde::Serialize;

use crate::application::usecases::output_error_code::OUTPUT_JSON;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;

pub struct OutputSchema<'a, T: Serialize + ?Sized>(&'a T);

impl<'a, T: Serialize + ?Sized> OutputSchema<'a, T> {
    pub fn json(value: &'a T) -> Result<String, AppError> {
        let schema = Self(value);
        serde_json::to_string(schema.0).or_fail(OUTPUT_JSON, || String::from("cannot encode result"))
    }
}
