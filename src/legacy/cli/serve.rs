use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::usecases::serve::listener_error_code::LISTENER_LISTEN;
use crate::application::usecases::serve::serve_use_case::ServeUseCase;
use crate::domain::app_error::app_error_types::AppError;
use crate::entrypoints::cli::serve::serve_entrypoint::ServeEntrypoint;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;
use crate::legacy::serve::Api;
use crate::legacy::text::tokenizer::Tokenizer;
use std::time::Instant;
pub fn run(entry: ServeEntrypoint, shim: &LegacyShim) -> anyhow::Result<()> {
    let args = entry.into_settings().legacy()?;
    let recorder = shim.recorder(args.record())?;
    let started = Instant::now();
    let gguf = Gguf::open_dir(shim, args.target())?;
    let tokenizer = Tokenizer::from_vocabulary(gguf.target_file().vocabulary())?;
    let tools = EngineTools::new(recorder, gguf.target_file(), None, &tokenizer, shim);
    ServeUseCase::new(&args, shim.weights(), shim.clock(), shim.console())
        .execute(tools, |jobs, receiver, scheduler| {
            let server = tiny_http::Server::http(("127.0.0.1", args.server().port()))
                .map_err(|e| AppError::new(LISTENER_LISTEN, format!("cannot listen on 127.0.0.1:{}: {e}", args.server().port())))?;
            eprintln!(
                "\rready in {:.1} s: http://127.0.0.1:{}/v1/chat/completions, {} streams of {} positions",
                started.elapsed().as_secs_f64(),
                args.server().port(),
                args.server().slots(),
                args.server().context()
            );
            let api = Api {
                clock: &*shim.clock(),
                tokenizer: &tokenizer,
                model: "qwen4-35b-a3b".to_owned(),
                default_tokens: args.server().max_tokens(),
                effort: args.server().effort(),
            };

            serve_until_stopped(&server, || api.serve(&server, &jobs), move || scheduler.run(&receiver))
        })
        .legacy()
}

/// End the listener after a fatal GPU error so a supervisor can restart the process.
pub fn serve_until_stopped(server: &tiny_http::Server, listen: impl FnOnce() + Send, work: impl FnOnce() -> Result<(), AppError>) -> Result<(), AppError> {
    std::thread::scope(|scope| {
        scope.spawn(listen);
        let result = work();
        server.unblock();
        result
    })
}
