use crate::application::usecases::tokenize::tokenize_use_case::TokenizeUseCase;
use crate::entrypoints::cli::tokenize::tokenize_entrypoint::TokenizeEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
pub fn run(entry: TokenizeEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    TokenizeUseCase::new(entry.into_settings(), shim.models()).execute(shim.console()).legacy()
}
