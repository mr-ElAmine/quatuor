use crate::domain::app_error::app_error_types::AppError;

/// Text to tokens and back, for the rest of the program.
pub trait TokenizerServiceInterface: Send + Sync {
    /// The tokens of `text`; with `special`, the strings of the control and user-defined tokens become those tokens.
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, AppError>;

    /// The bytes of `ids`; the control tokens only with `control`.
    fn decode(&self, ids: &[u32], control: bool) -> Vec<u8>;

    /// The id of the token written `text`, such as the stops `<|endoftext|>` and `<|im_end|>`.
    fn token_id(&self, text: &str) -> Option<u32>;

    /// The end-of-sequence token.
    fn eos(&self) -> u32;
}
