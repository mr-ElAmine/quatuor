use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::usecases::serve::serve_use_case::ServeUseCase;
use crate::configuration::container::app_container::AppContainer;
use crate::entrypoints::api::api_root::api_root_entrypoint::ApiRootEntrypoint;
use crate::entrypoints::cli::serve::serve_entrypoint::ServeEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;
pub fn run(entry: ServeEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    let args = entry.into_settings().legacy()?;
    let recorder = shim.recorder(args.record())?;
    let clock = shim.clock();
    let started = clock.now();
    let gguf = Gguf::open_dir(shim, args.target())?;
    let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
    let tools = EngineTools::new(recorder, gguf.target_file(), None, &tokenizer, shim);
    let serving = ServeUseCase::new(&args, shim.weights(), shim.clock(), shim.console());
    serving
        .execute(tools, |jobs, inbox, scheduler| {
            let api = ApiRootEntrypoint::new(args.server(), &tokenizer, &*clock, jobs, shim.console());
            serving.listen(shim.server(), started, &|exchange| api.handle(exchange), Box::new(move || scheduler.run(&inbox)))
        })
        .legacy()
}
