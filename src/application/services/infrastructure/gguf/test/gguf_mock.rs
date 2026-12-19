use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::gguf_infrastructure_interface::GgufInfrastructureInterface;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::model::model_gguf_types::GgufLayout;
use crate::domain::model::model_gguf_types::GgufModel;

mock! {
    /// The GGUF reader, for the service's tests: `MockGgufInfrastructure`.
    pub GgufInfrastructure {}

    impl GgufInfrastructureInterface for GgufInfrastructure {
        fn read(&self, bytes: &[u8]) -> Result<GgufLayout, AppError>;
    }
}

mock! {
    /// The GGUF models, for their consumers' tests: `MockGgufService`.
    pub GgufService {}

    impl GgufServiceInterface for GgufService {
        fn open(&self, folder: &FilePath) -> Result<GgufModel, AppError>;
        fn meta_u64(&self, model: &GgufModel, key: &str) -> Result<u64, AppError>;
        fn meta_f64(&self, model: &GgufModel, key: &str) -> Result<f64, AppError>;
        fn meta_str(&self, model: &GgufModel, key: &str) -> Result<String, AppError>;
        fn meta_u64_array(&self, model: &GgufModel, key: &str) -> Result<Vec<u64>, AppError>;
    }
}
