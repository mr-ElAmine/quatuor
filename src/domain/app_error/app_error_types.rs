use crate::domain::app_error::error_code_types::ErrorCode;

/// A failure: its code, V1's text for it, and the chain of its causes.
///
/// One pointer wide, so that `Result<T, AppError>` stays small. It does not implement `std::error::Error`:
/// no `?` converts a foreign failure silently, and `Execution` covers both `Result<T, E: Error>` and
/// `Result<T, AppError>`.
#[derive(Debug, PartialEq, Eq)]
pub struct AppError(Box<ErrorInner>);

#[derive(Debug, PartialEq, Eq)]
struct ErrorInner {
    code: ErrorCode,
    message: String,
    causes: Vec<String>,
}

impl AppError {
    /// Width of the cause number in a block report, as anyhow 1.0.105 prints it.
    const NUMBER_WIDTH: usize = 5;

    /// Indent of the continuation lines of a numbered cause: the number's width and ": ".
    const NUMBERED_INDENT: &str = "       ";

    /// Indent of every line of a single cause.
    const SINGLE_INDENT: &str = "    ";

    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self::caused_by(code, message.into(), Vec::new())
    }

    /// An error with its foreign chain; only the `Execution` conversions build one.
    pub(in crate::domain::app_error) fn caused_by(code: ErrorCode, message: String, causes: Vec<String>) -> Self {
        Self(Box::new(ErrorInner { code, message, causes }))
    }

    /// The message followed by the causes, outermost first: the causes of an error that wraps this one.
    pub(in crate::domain::app_error) fn into_chain(self) -> Vec<String> {
        let ErrorInner { message, mut causes, .. } = *self.0;
        causes.insert(0, message);
        causes
    }

    /// The code of the failure. Codes never reach an output: only tests read them.
    #[cfg(test)]
    pub fn code(&self) -> ErrorCode {
        self.0.code
    }

    /// anyhow's `{:#}` form: `message: cause0: cause1`.
    pub fn report_inline(&self) -> String {
        let mut text = self.0.message.clone();
        for cause in &self.0.causes {
            text.push_str(": ");
            text.push_str(cause);
        }
        text
    }

    /// What Rust's `main` printed for `Err(anyhow::Error)` (anyhow 1.0.105's `Debug`), without a backtrace.
    pub fn report_block(&self) -> String {
        if self.0.causes.is_empty() {
            return format!("Error: {}", self.0.message);
        }
        let numbered = self.0.causes.len() > 1;
        let causes: Vec<String> = self
            .0
            .causes
            .iter()
            .enumerate()
            .map(|(number, cause)| {
                if numbered {
                    format!("{number:>width$}: {}", Self::indented(cause, Self::NUMBERED_INDENT), width = Self::NUMBER_WIDTH)
                } else {
                    format!("{}{}", Self::SINGLE_INDENT, Self::indented(cause, Self::SINGLE_INDENT))
                }
            })
            .collect();
        format!("Error: {}\n\nCaused by:\n{}", self.0.message, causes.join("\n"))
    }

    /// The text with `indent` after each of its newlines.
    fn indented(text: &str, indent: &str) -> String {
        let mut indented = String::with_capacity(text.len());
        for character in text.chars() {
            indented.push(character);
            if character == '\n' {
                indented.push_str(indent);
            }
        }
        indented
    }
}
