use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::tensor_file_infrastructure_interface::TensorFileInfrastructureInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::model::model_tensor_file_types::TensorFile;
use crate::domain::model::model_tensor_file_types::TensorFileLayout;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;

mock! {
    /// The safetensors reader, for the service's tests: `MockTensorFileInfrastructure`.
    pub TensorFileInfrastructure {}

    impl TensorFileInfrastructureInterface for TensorFileInfrastructure {
        fn read(&self, bytes: &[u8]) -> Result<TensorFileLayout, AppError>;
    }
}

mock! {
    /// The safetensors files, for their consumers' tests: `MockTensorFileService`.
    pub TensorFileService {}

    impl TensorFileServiceInterface for TensorFileService {
        fn open(&self, path: &FilePath) -> Result<TensorFile, AppError>;
        fn tensor(&self, file: &TensorFile, name: &str) -> Result<TensorFileTensor, AppError>;
    }
}
