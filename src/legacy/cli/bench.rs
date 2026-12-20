use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::usecases::bench::bench_use_case::BenchUseCase;
use crate::entrypoints::cli::bench::bench_entrypoint::BenchEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;
use crate::legacy::text::tokenizer::Tokenizer;
pub fn run(entry: BenchEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    let args = entry.into_settings();
    let recorder = shim.recorder(args.engine().record())?;
    let gguf = Gguf::open_dir(shim, args.engine().target())?;
    let tokenizer = Tokenizer::from_vocabulary(gguf.target_file().vocabulary())?;
    let tools = EngineTools::new(recorder, gguf.target_file(), None, &tokenizer, shim);
    BenchUseCase::new(args, shim.weights(), shim.clock(), shim.console(), shim.journal()).execute(tools).legacy()
}
