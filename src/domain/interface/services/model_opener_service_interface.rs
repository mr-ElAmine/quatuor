use std::path::Path;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;

/// The tools V1 makes later, each where V1 makes it: the draft folder's files, then the GPU.
pub trait ModelOpenerServiceInterface {
    type Adapter;

    /// The draft folder `dir`: its `config.json` and its safetensors file, `Q8_0` where V1 quantizes with `quantize`.
    fn open_draft(&self, dir: &Path, quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>, AppError>;

    /// The GPU adapter of the engine.
    fn adapter(&self) -> Result<Self::Adapter, AppError>;
}
