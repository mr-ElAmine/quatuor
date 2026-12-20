use crate::application::usecases::check::check_use_case::CheckUseCase;
use crate::entrypoints::cli::check::check_entrypoint::CheckEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
pub fn run(entry: CheckEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    CheckUseCase::new(entry.into_settings(), shim.models(), shim.parallel()).execute(shim.console()).legacy()
}
