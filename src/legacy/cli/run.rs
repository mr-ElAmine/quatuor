use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::usecases::run::run_use_case::RunUseCase;
use crate::entrypoints::cli::run::run_entrypoint::RunEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;
use crate::legacy::text::tokenizer::Tokenizer;
pub fn run(entry: RunEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    let args = entry.into_settings();
    let recorder = shim.recorder(args.engine().record())?;
    let gguf = Gguf::open_dir(shim, args.engine().target())?;
    let tokenizer = Tokenizer::from_vocabulary(gguf.target_file().vocabulary())?;
    let tools = EngineTools::new(recorder, gguf.target_file(), Some(gguf.file()), &tokenizer, shim);
    RunUseCase::new(args, shim.weights(), shim.clock(), shim.console(), shim.parallel()).execute(tools).legacy()
}
