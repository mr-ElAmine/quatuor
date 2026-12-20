use std::collections::BTreeMap;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::tokenizer_infrastructure_interface::TokenizerInfrastructureInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

/// The tokenizer of the GPU-free replay: it gives back the ids of V1's prompts (`tests/recordings/v1/prompts.json`)
/// without tokenizing. A registered text gives its recorded ids, the whole prompt; another text with the special
/// tokens on is a piece of the chat template, whose ids the prompt already holds, and gives none; any other text fails.
/// Decoding gives no byte: the replay compares no text.
pub struct TokenizerPromptsMock {
    prompts: BTreeMap<String, Vec<u32>>,
    tokens: BTreeMap<String, u32>,
    eos: u32,
}

impl TokenizerPromptsMock {
    /// A tokenizer that gives each text of `prompts` its ids, and the special tokens of `tokens` their ids.
    pub fn new(prompts: BTreeMap<String, Vec<u32>>, tokens: BTreeMap<String, u32>, eos: u32) -> Self {
        Self { prompts, tokens, eos }
    }
}

impl TokenizerServiceInterface for TokenizerPromptsMock {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, AppError> {
        match self.prompts.get(text) {
            Some(ids) => Ok(ids.clone()),
            None if special => Ok(Vec::new()),
            None => Err(AppError::new(TEST_FAILED, format!("the replay has no prompt for {text:?}"))),
        }
    }

    fn decode(&self, _ids: &[u32], _control: bool) -> Vec<u8> {
        Vec::new()
    }

    fn token_id(&self, text: &str) -> Option<u32> {
        self.tokens.get(text).copied()
    }

    fn eos(&self) -> u32 {
        self.eos
    }
}

pub struct PartialByteMock;

impl TokenizerInfrastructureInterface for PartialByteMock {
    fn encode(&self, _text: &str, special: bool) -> Result<Vec<u32>, AppError> {
        Ok(vec![u32::from(special)])
    }

    fn decode(&self, _ids: &[u32], control: bool) -> Vec<u8> {
        if control { vec![0xa1] } else { Vec::new() }
    }

    fn token_id(&self, text: &str) -> Option<u32> {
        (text == "end").then_some(1)
    }

    fn eos(&self) -> u32 {
        1
    }
}
