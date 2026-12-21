use std::fmt;

/// A failed check: what is wrong, where, and how to fix it.
pub struct CheckError {
    message: String,
}

impl CheckError {
    pub fn new(message: String) -> Self {
        Self { message }
    }

    /// The same failure, with the step that found it in front.
    pub fn in_step(self, step: &str) -> Self {
        Self { message: format!("check failed at step `{step}`:\n{}", self.message) }
    }
}

impl fmt::Display for CheckError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl fmt::Debug for CheckError {
    // `main` returns the error, and Rust prints it through `Debug`: the plain message reads best.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

pub type Checked<T = ()> = Result<T, CheckError>;

impl CheckError {
    pub fn require(condition: bool, message: impl Into<String>) -> Checked {
        if condition { Ok(()) } else { Err(Self::new(message.into())) }
    }
}

impl From<std::io::Error> for CheckError {
    fn from(error: std::io::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<serde_json::Error> for CheckError {
    fn from(error: serde_json::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<ureq::Error> for CheckError {
    fn from(error: ureq::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<regex::Error> for CheckError {
    fn from(error: regex::Error) -> Self {
        Self::new(error.to_string())
    }
}
