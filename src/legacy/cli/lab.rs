use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::random::random_service::RandomService;
use crate::application::usecases::lab::lab_use_case::LabUseCase;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::entrypoints::cli::lab::lab_entrypoint::LabEntrypoint;
use crate::infrastructure::random::rand::rand_infrastructure::RandInfrastructure;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};

pub fn run(entry: LabEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    let random = RandomService::new(Box::new(RandInfrastructure));
    LabUseCase::new(entry.into_settings(), shim.models(), shim.console(), shim.clock(), shim.weights(), shim.journal(), &random)
        .execute(GpuService::new(shim.adapter().legacy()?, None))
        .legacy()
}
