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
