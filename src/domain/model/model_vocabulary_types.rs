/// The tokenizer's vocabulary as the target's GGUF stores it: its model and pre-tokenizer names, the string and the
/// GGUF type of each token, the merges in rank order and the end-of-sequence token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerVocabulary {
    model: String,
    pre: String,
    tokens: Vec<String>,
    types: Vec<u64>,
    merges: Vec<String>,
    eos: u32,
}

impl TokenizerVocabulary {
    pub fn new(model: String, pre: String, tokens: Vec<String>, types: Vec<u64>, merges: Vec<String>, eos: u32) -> Self {
        Self { model, pre, tokens, types, merges, eos }
    }

    /// `tokenizer.ggml.model`.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// `tokenizer.ggml.pre`.
    pub fn pre(&self) -> &str {
        &self.pre
    }

    /// The byte-alphabet string of each token, by id.
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// The GGUF type of each token, by id: 3 for a control token, 4 for a user-defined one.
    pub fn types(&self) -> &[u64] {
        &self.types
    }

    /// The merges, `left right`, by rank.
    pub fn merges(&self) -> &[String] {
        &self.merges
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }
}
