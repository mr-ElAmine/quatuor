use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;

mock! {
    /// The file system, for the service's tests: `MockFilesInfrastructure`.
    pub FilesInfrastructure {}

    impl FilesInfrastructureInterface for FilesInfrastructure {
        fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError>;
    }
}

mock! {
    /// The files, for their consumers' tests: `MockFilesService`.
    pub FilesService {}

    impl FilesServiceInterface for FilesService {
        fn append_line(&self, path: &FilePath, line: &str) -> Result<(), AppError>;
    }
}
