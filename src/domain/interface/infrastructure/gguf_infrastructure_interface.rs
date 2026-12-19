use crate::domain::app_error::app_error_types::AppError;
use crate::domain::model::model_gguf_types::GgufLayout;

/// A reader of the GGUF format.
pub trait GgufInfrastructureInterface: Send + Sync {
    /// Reads the header of one GGUF shard: its metadata and its tensor records.
    fn read(&self, bytes: &[u8]) -> Result<GgufLayout, AppError>;
}
