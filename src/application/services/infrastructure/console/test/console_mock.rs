use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::console_infrastructure_interface::ConsoleInfrastructureInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;

type WriteResult = Result<(), AppError>;
mock! {
    /// The standard streams, for the service's tests: `MockConsoleInfrastructure`.
    pub ConsoleInfrastructure {}

    impl ConsoleInfrastructureInterface for ConsoleInfrastructure {
        fn write_out(&self, text: &str) -> WriteResult;
        fn flush_out(&self) -> WriteResult;
        fn write_err(&self, text: &str) -> WriteResult;
    }
}

mock! {
    /// The console, for its consumers' tests: `MockConsoleService`.
    pub ConsoleService {}

    impl ConsoleServiceInterface for ConsoleService {
        fn out(&self, text: &str) -> WriteResult;
        fn err(&self, text: &str) -> WriteResult;
        fn flush_out(&self) -> WriteResult;
        fn out_line(&self, text: &str) -> WriteResult;
        fn err_line(&self, text: &str) -> WriteResult;
    }
}
