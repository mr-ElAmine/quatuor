use std::error::Error;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::app_error_types::PublicKind;
use crate::domain::app_error::error_code_types::ErrorCode;

/// The one conversion of a failure into an `AppError`. The message closure runs only on failure.
pub trait Execution<T> {
    fn or_fail(self, code: ErrorCode, message: impl FnOnce() -> String) -> Result<T, AppError>;
}

/// A foreign failure: it and its sources become the causes, outermost first.
impl<T, E: Error> Execution<T> for Result<T, E> {
    fn or_fail(self, code: ErrorCode, message: impl FnOnce() -> String) -> Result<T, AppError> {
        self.map_err(|error| {
            let mut causes = vec![error.to_string()];
            let mut source = error.source();
            while let Some(cause) = source {
                causes.push(cause.to_string());
                source = cause.source();
            }
            AppError::caused_by(code, message(), causes)
        })
    }
}

/// Context over an `AppError`: its message and causes become the causes of the new one.
impl<T> Execution<T> for Result<T, AppError> {
    fn or_fail(self, code: ErrorCode, message: impl FnOnce() -> String) -> Result<T, AppError> {
        self.map_err(|inner| AppError::caused_by(code, message(), inner.into_chain()))
    }
}

/// An empty option: no cause.
impl<T> Execution<T> for Option<T> {
    fn or_fail(self, code: ErrorCode, message: impl FnOnce() -> String) -> Result<T, AppError> {
        self.ok_or_else(|| AppError::new(code, message()))
    }
}

pub trait PublicExecution<T> {
    fn or_public(self, kind: PublicKind) -> Result<T, AppError>;
}

impl<T> PublicExecution<T> for Result<T, AppError> {
    fn or_public(self, kind: PublicKind) -> Result<T, AppError> {
        self.map_err(|e| e.public(kind))
    }
}
