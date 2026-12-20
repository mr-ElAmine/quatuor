use crate::application::usecases::reference::reference_use_case::ReferenceUseCase;
use crate::entrypoints::cli::reference::reference_entrypoint::ReferenceEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
pub fn run(entry: ReferenceEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    ReferenceUseCase::new(entry.into_settings(), shim.models(), shim.console(), shim.parallel(), shim.clock()).execute().legacy()
}
