use std::sync::Arc;

use crate::application::services::infrastructure::tensor_file::tensor_file_error_code::TENSOR_FILE_TENSOR_MISSING;
use crate::application::services::infrastructure::tensor_file::tensor_file_error_code::TENSOR_FILE_TYPE_INVALID;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::tensor_file_infrastructure_interface::TensorFileInfrastructureInterface;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::model::model_tensor_file_types::TensorFile;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;

/// Safetensors files for the rest of the program: mapped, then read by the `tensor_file` adapter.
pub struct TensorFileService {
    adapter: Arc<dyn TensorFileInfrastructureInterface>,
    mmap: Arc<dyn MmapServiceInterface>,
}

impl TensorFileService {
    /// The one element type of the draft's tensors.
    const DTYPE: &str = "BF16";

    pub fn new(adapter: Arc<dyn TensorFileInfrastructureInterface>, mmap: Arc<dyn MmapServiceInterface>) -> Self {
        Self { adapter, mmap }
    }
}

impl TensorFileServiceInterface for TensorFileService {
    fn open(&self, path: &FilePath) -> Result<TensorFile, AppError> {
        let region = self.mmap.open(path)?;
        let layout = self.adapter.read(region.bytes())?;
        if let Some((name, tensor)) = layout.tensors().iter().find(|(_, tensor)| tensor.dtype() != Self::DTYPE) {
            return Err(AppError::new(TENSOR_FILE_TYPE_INVALID, format!("tensor {name} is {}, expected {}", tensor.dtype(), Self::DTYPE)));
        }
        Ok(TensorFile::new(region, layout))
    }

    fn tensor(&self, file: &TensorFile, name: &str) -> Result<TensorFileTensor, AppError> {
        file.tensors().get(name).cloned().or_fail(TENSOR_FILE_TENSOR_MISSING, || format!("missing tensor {name}"))
    }
}
