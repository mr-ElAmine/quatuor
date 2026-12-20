use crate::application::services::journal::journal_service::JournalService;
use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::domain::interface::services::server_service_interface::ServerServiceInterface;

use std::error::Error;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::model::draft_file::draft_file_service::DraftFileService;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::legacy::cli;
use crate::legacy::legacy_error_code::LEGACY_FAILED;

/// The tools the V1 code reaches through the boundary, and the conversions of its errors.
pub struct LegacyShim {
    clock: Arc<dyn ClockServiceInterface>,
    files: Arc<dyn FilesServiceInterface>,
    gguf: Arc<dyn GgufServiceInterface>,
    tensor_files: Arc<dyn TensorFileServiceInterface>,
    model_config: ModelConfigService,
    weights: WeightsService,
    server: Arc<dyn ServerServiceInterface>,
    parallel: Arc<dyn ParallelServiceInterface>,
    console: Arc<dyn ConsoleServiceInterface>,
}

/// An `AppError` carried through V1 code inside an `anyhow::Error`; it reads as `report_inline`.
#[derive(Debug)]
struct LegacyFailure(AppError);

impl fmt::Display for LegacyFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0.report_inline())
    }
}

impl Error for LegacyFailure {}

impl LegacyShim {
    pub fn new(
        clock: Arc<dyn ClockServiceInterface>,
        files: Arc<dyn FilesServiceInterface>,
        gguf: Arc<dyn GgufServiceInterface>,
        tensor_files: Arc<dyn TensorFileServiceInterface>,
        model_config: ModelConfigService,
        server: Arc<dyn ServerServiceInterface>,
        parallel: Arc<dyn ParallelServiceInterface>,
        console: Arc<dyn ConsoleServiceInterface>,
    ) -> Self {
        let weights = WeightsService::new(Arc::clone(&parallel));
        Self { clock, files, gguf, tensor_files, model_config, weights, server, parallel, console }
    }

    /// Runs the V1 command line.
    pub fn run(&self) -> Result<(), AppError> {
        Self::convert(cli::run(self))
    }

    /// An `anyhow` result as an `AppError` result: the outermost text is the message, and the rest of the
    /// chain becomes the causes, so that `report_block` prints V1's "Caused by:" block.
    pub fn convert<T>(result: anyhow::Result<T>) -> Result<T, AppError> {
        let error = match result {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        let error = match error.downcast::<LegacyFailure>() {
            Ok(LegacyFailure(inner)) => return Err(inner),
            Err(error) => error,
        };
        let message = error.to_string();
        match error.chain().nth(1) {
            Some(cause) => Err(cause).or_fail(LEGACY_FAILED, || message),
            None => Err(AppError::new(LEGACY_FAILED, message)),
        }
    }

    pub fn journal(&self) -> JournalService<'_> {
        JournalService::new(&*self.clock, &*self.files)
    }
    pub fn server(&self) -> &dyn ServerServiceInterface {
        &*self.server
    }
    pub fn console(&self) -> &dyn ConsoleServiceInterface {
        &*self.console
    }
    /// The clock, for the engine's profile.
    pub fn clock(&self) -> Arc<dyn ClockServiceInterface> {
        Arc::clone(&self.clock)
    }

    /// The weights service, for the engine and the draft.
    pub fn parallel(&self) -> &dyn ParallelServiceInterface {
        &*self.parallel
    }
    pub fn weights(&self) -> &WeightsService {
        &self.weights
    }

    pub fn models(&self) -> ModelAccessService<'_> {
        ModelAccessService::new(&*self.gguf, &self.model_config, &*self.tensor_files, &*self.files, AppContainer::tokenizer)
    }
    /// The target's GGUF shards in `dir`, mapped and read.
    pub fn target_file(&self, dir: &Path) -> Result<TargetFileService, AppError> {
        self.models().target(dir)
    }

    /// The draft's folder `dir`: its config.json and its safetensors file, Q8_0 where V1 quantizes with `quantize`.
    pub fn draft_file(&self, dir: &Path, quantize: bool) -> Result<DraftFileService, AppError> {
        DraftFileService::open(self.files.as_ref(), self.tensor_files.as_ref(), &FilePath::new(dir.to_path_buf()), quantize)
    }

    /// The recorder of `--record`, writing to `path`, when the option is given.
    pub fn recorder(&self, path: Option<&Path>) -> anyhow::Result<Option<GpuRecorderService>> {
        let Some(path) = path else {
            return Ok(None);
        };
        let writer = self.files.create_writer(&FilePath::new(path.to_path_buf())).map_err(Self::into_anyhow)?;
        Ok(Some(GpuRecorderService::new(writer)))
    }

    /// An `AppError` that crosses V1 code: `convert` gives it back unchanged.
    pub fn into_anyhow(error: AppError) -> anyhow::Error {
        anyhow::Error::new(LegacyFailure(error))
    }
}

/// The `?` of V1's code on a result of the V1.5 foundation.
pub trait LegacyResult<T> {
    fn legacy(self) -> anyhow::Result<T>;
}

impl<T> LegacyResult<T> for Result<T, AppError> {
    fn legacy(self) -> anyhow::Result<T> {
        self.map_err(LegacyShim::into_anyhow)
    }
}
