pub enum Event {
    Text(String),
    Call(String),
    End(Summary),
    Error(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token.
    Stop,
    /// The token budget or the slot's context.
    Length,
}

/// The counts and times of a finished request, in seconds from its reception.
pub struct Summary {
    finish: Finish,
    prompt_tokens: usize,
    reused_tokens: usize,
    completion_tokens: usize,
    admitted: f64,
    first_token: f64,
    ended: f64,
}

impl Summary {
    pub fn new(finish: Finish, prompt_tokens: usize, reused_tokens: usize, completion_tokens: usize, admitted: f64, first_token: f64, ended: f64) -> Self {
        Self { finish, prompt_tokens, reused_tokens, completion_tokens, admitted, first_token, ended }
    }

    pub fn finish(&self) -> Finish {
        self.finish
    }

    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    pub fn reused_tokens(&self) -> usize {
        self.reused_tokens
    }

    pub fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }

    pub fn admitted(&self) -> f64 {
        self.admitted
    }

    pub fn first_token(&self) -> f64 {
        self.first_token
    }

    pub fn ended(&self) -> f64 {
        self.ended
    }
}

impl Event {
    /// Takes the longest prefix of `bytes` that is complete UTF-8 text; an invalid sequence is
    /// replaced, an unfinished one stays for the next tokens.
    pub fn utf8_prefix(bytes: &mut Vec<u8>) -> String {
        let end = match std::str::from_utf8(bytes) {
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Ok(_) | Err(_) => bytes.len(),
        };
        let rest = bytes.split_off(end);
        let text = String::from_utf8_lossy(bytes).into_owned();
        *bytes = rest;
        text
    }
}
