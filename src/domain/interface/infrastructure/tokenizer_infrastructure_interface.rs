use crate::domain::app_error::app_error_types::AppError;

pub trait TokenizerInfrastructureInterface: Send + Sync {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, AppError>;
    fn decode(&self, ids: &[u32], control: bool) -> Vec<u8>;
    fn token_id(&self, text: &str) -> Option<u32>;
    fn eos(&self) -> u32;
}
