use crate::application::usecases::inspect::inspect_use_case::InspectUseCase;
use crate::entrypoints::cli::inspect::inspect_entrypoint::InspectEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
pub fn run(entry: InspectEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    InspectUseCase::new(entry.into_settings(), shim.models(), shim.console()).execute().legacy()
}
