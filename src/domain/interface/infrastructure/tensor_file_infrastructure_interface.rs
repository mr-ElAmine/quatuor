use crate::domain::app_error::app_error_types::AppError;
use crate::domain::model::model_tensor_file_types::TensorFileLayout;

/// A reader of the safetensors format.
pub trait TensorFileInfrastructureInterface: Send + Sync {
    /// Reads the header of a safetensors file: the element type, shape and bytes of each tensor, names sorted.
    fn read(&self, bytes: &[u8]) -> Result<TensorFileLayout, AppError>;
}
