use crate::application::usecases::agree::agree_use_case::AgreeUseCase;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::entrypoints::cli::agree::agree_entrypoint::AgreeEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
pub fn run(entry: AgreeEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    AgreeUseCase::new(entry.into_settings().legacy()?, shim.models(), shim.console(), shim.clock(), shim.weights()).execute(|| shim.adapter()).legacy()
}
