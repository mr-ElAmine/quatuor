use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::tokenizer_infrastructure_interface::TokenizerInfrastructureInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;

pub struct TokenizerService {
    adapter: Box<dyn TokenizerInfrastructureInterface>,
}

impl TokenizerService {
    pub fn new(adapter: impl TokenizerInfrastructureInterface + 'static) -> Self {
        Self { adapter: Box::new(adapter) }
    }
}

impl TokenizerServiceInterface for TokenizerService {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, AppError> {
        self.adapter.encode(text, special)
    }

    fn decode(&self, ids: &[u32], control: bool) -> Vec<u8> {
        self.adapter.decode(ids, control)
    }

    fn token_id(&self, text: &str) -> Option<u32> {
        self.adapter.token_id(text)
    }

    fn eos(&self) -> u32 {
        self.adapter.eos()
    }
}
