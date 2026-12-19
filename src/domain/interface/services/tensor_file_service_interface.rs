use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::model::model_tensor_file_types::TensorFile;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;

/// Safetensors files for the rest of the program.
pub trait TensorFileServiceInterface: Send + Sync {
    /// Maps the file and reads its header; every tensor must be bfloat16, as the draft's are.
    fn open(&self, path: &FilePath) -> Result<TensorFile, AppError>;

    /// The tensor of that name.
    fn tensor(&self, file: &TensorFile, name: &str) -> Result<TensorFileTensor, AppError>;
}
