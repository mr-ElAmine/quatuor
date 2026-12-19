//! The boundary between the V1 code and the V1.5 foundation; it leaves with `src/legacy/`.

use std::error::Error;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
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
    ) -> Self {
        Self { clock, files, gguf, tensor_files }
    }

    /// Runs the V1 command line.
    pub fn run(&self) -> Result<(), AppError> {
        Self::convert(cli::run(self))
    }

    /// An `anyhow` result as an `AppError` result: the outermost text is the message, and the rest of the
    /// chain becomes the causes, so that `report_block` prints V1's "Caused by:" block.
    pub fn convert(result: anyhow::Result<()>) -> Result<(), AppError> {
        let Err(error) = result else {
            return Ok(());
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

    pub fn unix_seconds(&self) -> u64 {
        self.clock.unix_seconds()
    }

    pub fn append_line(&self, path: &Path, line: &str) -> anyhow::Result<()> {
        self.files.append_line(&FilePath::new(path.to_path_buf()), line).map_err(Self::into_anyhow)
    }

    /// The clock, for the engine's profile.
    pub fn clock(&self) -> Arc<dyn ClockServiceInterface> {
        Arc::clone(&self.clock)
    }

    /// The GGUF models, for the view of the target's shards.
    pub fn gguf(&self) -> Arc<dyn GgufServiceInterface> {
        Arc::clone(&self.gguf)
    }

    /// The safetensors files, for the draft.
    pub fn tensor_files(&self) -> &dyn TensorFileServiceInterface {
        self.tensor_files.as_ref()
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
