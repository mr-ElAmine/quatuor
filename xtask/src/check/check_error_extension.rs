use std::fmt;

use crate::check::check_error_types::CheckError;

/// The one conversion of a foreign failure or an empty value into a `CheckError`.
pub trait OrFail<T> {
    fn or_fail(self, message: impl FnOnce() -> String) -> Result<T, CheckError>;
}

impl<T, E: fmt::Display> OrFail<T> for Result<T, E> {
    fn or_fail(self, message: impl FnOnce() -> String) -> Result<T, CheckError> {
        match self {
            Ok(value) => Ok(value),
            Err(cause) => Err(CheckError::new(format!("{}: {cause}", message()))),
        }
    }
}

impl<T> OrFail<T> for Option<T> {
    fn or_fail(self, message: impl FnOnce() -> String) -> Result<T, CheckError> {
        match self {
            Some(value) => Ok(value),
            None => Err(CheckError::new(message())),
        }
    }
}
