use crate::application::services::infrastructure::console::test::console_mock::MockConsoleService;
use std::sync::Arc;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufService;
use crate::application::services::infrastructure::server::test::server_mock::ServerMock;
use crate::application::services::infrastructure::tensor_file::test::tensor_file_mock::MockTensorFileService;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;

/// A container over these clock, files and parallel doubles; its model tools expect no call.
pub fn container(clock: MockClockService, files: MockFilesService, parallel: Arc<dyn ParallelServiceInterface>) -> AppContainer {
    AppContainer::new(
        Arc::new(clock),
        Arc::new(files),
        Arc::new(MockGgufService::new()),
        Arc::new(MockTensorFileService::new()),
        Arc::new(ServerMock),
        parallel,
        {
            let mut console = MockConsoleService::new();
            console.expect_out().returning(|_| Ok(()));
            console.expect_out_line().returning(|_| Ok(()));
            console.expect_err().returning(|_| Ok(()));
            console.expect_err_line().returning(|_| Ok(()));
            console.expect_flush_out().returning(|| Ok(()));
            Arc::new(console)
        },
    )
}
