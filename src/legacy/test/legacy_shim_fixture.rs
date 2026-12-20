use std::sync::Arc;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufService;
use crate::application::services::infrastructure::tensor_file::test::tensor_file_mock::MockTensorFileService;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::legacy::legacy_shim::LegacyShim;

/// A shim over these clock, files and parallel doubles; its model tools expect no call.
pub fn shim(clock: MockClockService, files: MockFilesService, parallel: Arc<dyn ParallelServiceInterface>) -> LegacyShim {
    LegacyShim::new(
        Arc::new(clock),
        Arc::new(files),
        Arc::new(MockGgufService::new()),
        Arc::new(MockTensorFileService::new()),
        ModelConfigService::new(Arc::new(MockGgufService::new())),
        WeightsService::new(Arc::clone(&parallel)),
        parallel,
    )
}
