use std::process::ExitCode;
use std::sync::Arc;

use crate::application::services::infrastructure::clock::clock_service::ClockService;
use crate::application::services::infrastructure::console::console_service::ConsoleService;
use crate::application::services::infrastructure::files::files_service::FilesService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::infrastructure::clock::std_time::std_time_infrastructure::StdTimeInfrastructure;
use crate::infrastructure::console::std_io::std_io_infrastructure::StdIoInfrastructure;
use crate::infrastructure::files::std_fs::std_fs_infrastructure::StdFsInfrastructure;
use crate::legacy::legacy_shim::LegacyShim;

/// The composition root: it builds each tool once and hands it to its consumers.
pub struct AppContainer {
    console: Arc<dyn ConsoleServiceInterface>,
    legacy: LegacyShim,
}

impl AppContainer {
    pub fn build() -> Self {
        let console = Arc::new(ConsoleService::new(Arc::new(StdIoInfrastructure)));
        let clock = Arc::new(ClockService::new(Arc::new(StdTimeInfrastructure::default())));
        let files = Arc::new(FilesService::new(Arc::new(StdFsInfrastructure)));
        Self { console, legacy: LegacyShim::new(clock, files) }
    }

    pub fn console(&self) -> &dyn ConsoleServiceInterface {
        self.console.as_ref()
    }

    /// The V1 command line, until its commands leave `src/legacy/`.
    pub fn legacy(&self) -> &LegacyShim {
        &self.legacy
    }

    /// The exit code of a command: 0, or 1 after its error report on stderr.
    pub fn exit_code(console: &dyn ConsoleServiceInterface, result: Result<(), AppError>) -> ExitCode {
        let Err(error) = result else {
            return ExitCode::SUCCESS;
        };
        match console.err_line(&error.report_block()) {
            // When stderr itself fails there is nowhere left to report: the exit code still says failure.
            Ok(()) | Err(_) => ExitCode::FAILURE,
        }
    }
}
