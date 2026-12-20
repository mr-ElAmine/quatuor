use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::legacy_shim::LegacyShim;
use std::path::Path;
impl ModelOpenerServiceInterface for LegacyShim {
    type Adapter = Objc2MetalInfrastructure;

    fn open_draft(&self, dir: &Path, quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>, AppError> {
        Ok(Box::new(self.draft_file(dir, quantize)?))
    }

    fn adapter(&self) -> Result<Objc2MetalInfrastructure, AppError> {
        Objc2MetalInfrastructure::new()
    }
}
