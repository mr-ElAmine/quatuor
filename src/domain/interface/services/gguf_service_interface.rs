use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::model::model_gguf_types::GgufModel;

/// GGUF models for the rest of the program.
pub trait GgufServiceInterface: Send + Sync {
    /// Maps and reads every `*.gguf` shard of the folder, in name order; a later shard does not replace a key.
    fn open(&self, folder: &FilePath) -> Result<GgufModel, AppError>;

    /// An integer of the metadata; a signed one counts when it is not negative.
    fn meta_u64(&self, model: &GgufModel, key: &str) -> Result<u64, AppError>;

    /// A number of the metadata, float or integer.
    fn meta_f64(&self, model: &GgufModel, key: &str) -> Result<f64, AppError>;

    /// A string of the metadata.
    fn meta_str(&self, model: &GgufModel, key: &str) -> Result<String, AppError>;

    /// An array of integers of the metadata.
    fn meta_u64_array(&self, model: &GgufModel, key: &str) -> Result<Vec<u64>, AppError>;
}
