use serde::Serialize;

use crate::application::services::journal::journal_error_code::JOURNAL_ENCODE;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;

#[derive(Serialize)]
pub struct JournalSchema<'a, T: Serialize> {
    unix_time: u64,
    experiment: &'a str,
    result: &'a T,
}

impl<'a, T: Serialize> JournalSchema<'a, T> {
    pub fn entry(experiment: &'a str, result: &'a T) -> impl FnOnce(u64) -> Result<String, AppError> + 'a {
        move |unix_time| serde_json::to_string(&Self { unix_time, experiment, result }).or_fail(JOURNAL_ENCODE, || String::from("cannot encode journal entry"))
    }
}
