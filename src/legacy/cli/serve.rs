//! `quatuor serve`: an OpenAI-style chat completion API on the loopback interface.

use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};

use crate::entrypoints::cli::prompt::validation::prompt_schema::EffortArg;

use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::domain::decoding::decoding_constants::DRAFT_VOCAB;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::text::chat_types::{Message, Role};
use crate::legacy::legacy_shim::LegacyResult;
use crate::legacy::legacy_shim::LegacyShim;
use crate::legacy::model::target_file::Gguf;
use crate::legacy::serve::{Api, Scheduler};
use crate::legacy::text::tokenizer::Tokenizer;

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    /// Folder of the DFlash2 draft.
    #[arg(long)]
    draft: PathBuf,
    /// Port on 127.0.0.1; the server listens on the loopback interface only.
    #[arg(long, default_value_t = 8088)]
    port: u16,
    /// Streams served at once, at most 16: a verify cycle holds a draft block of 8 rows for
    /// each (VERIFY_ROWS).
    #[arg(long, default_value_t = 6)]
    slots: usize,
    /// Positions of each stream, prompt and answer. Past 2048, the QSA layers attend sparsely
    /// through the indexer, and the context is a multiple of 4.
    #[arg(long, default_value_t = 2048)]
    context: usize,
    /// Tokens of an answer whose request gives no limit.
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    /// The reasoning effort of requests that name none.
    #[arg(long, value_enum, default_value = "off")]
    effort: EffortArg,
    /// Verify only the leading drafted tokens whose probabilities, multiplied, stay above this;
    /// by default, the one of `draft::default_threshold` for the streams of each cycle.
    #[arg(long)]
    threshold: Option<f32>,
    /// The draft's vocabulary head keeps the tokens below this id and the control tokens.
    #[arg(long, default_value_t = DRAFT_VOCAB)]
    draft_vocab: usize,
    /// Keep the draft's matrices in bf16; by default they become Q8_0 (half the bytes).
    #[arg(long)]
    draft_bf16: bool,
    /// Run every kernel in float: exact and slower.
    #[arg(long)]
    exact: bool,
    /// Record every GPU event into this file, one JSON line each.
    #[arg(long)]
    record: Option<PathBuf>,
}

/// `serve` on the command line: V1's tools, the engine warmed up, then the requests of the HTTP server.
pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    ensure!((1..=VERIFY_ROWS / D_BLOCK).contains(&args.slots), "--slots runs from 1 to {}", VERIFY_ROWS / D_BLOCK);
    let recorder = shim.recorder(args.record.as_deref())?;
    let started = Instant::now();
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = Tokenizer::from_vocabulary(gguf.target_file().vocabulary())?;
    let tools = EngineTools::new(recorder, gguf.target_file(), None, &tokenizer, shim);
    serve(args, shim, tools, |scheduler| {
        let server = tiny_http::Server::http(("127.0.0.1", args.port)).map_err(|e| anyhow!("cannot listen on 127.0.0.1:{}: {e}", args.port))?;
        eprintln!(
            "\rready in {:.1} s: http://127.0.0.1:{}/v1/chat/completions, {} streams of {} positions",
            started.elapsed().as_secs_f64(),
            args.port,
            args.slots,
            args.context
        );
        let api = Api { tokenizer: &tokenizer, model: "qwen4-35b-a3b".to_owned(), default_tokens: args.max_tokens, effort: args.effort.effort() };
        let (jobs, receiver) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| api.serve(&server, &jobs));
            scheduler.run(receiver)
        })
    })
}

/// The serving of `serve` with the tools its caller built: the engine, the draft and the scheduler, warmed up, then
/// `listen`, which runs the scheduler on the requests' jobs. The weights service comes from `shim`.
pub fn serve<O: ModelOpenerServiceInterface>(
    args: &Args,
    shim: &LegacyShim,
    mut tools: EngineTools<'_, O>,
    listen: impl FnOnce(Scheduler<'_, '_, O::Adapter>) -> Result<()>,
) -> Result<()>
where
    O::Adapter: GpuInfrastructureInterface,
{
    let recorder = tools.recorder();
    let target_file = tools.target();
    let tokenizer = tools.tokenizer();
    let opener = tools.opener();
    let draft_file = opener.open_draft(&args.draft, !args.draft_bf16).legacy()?;
    let captures = draft_file.config().targets().to_vec();
    let loader = ModelLoadingService::new(shim.weights(), target_file, shim.clock(), args.slots, args.context);
    let mut engine = loader.load(GpuService::new(opener.adapter().legacy()?, recorder), Vec::new(), captures, |line| eprint!("{line}")).legacy()?;
    engine.set_half_experts(!args.exact);
    engine.set_half_dense(!args.exact);
    loader.draft(&mut engine, draft_file.as_ref(), args.draft_vocab).legacy()?;
    let mut scheduler = Scheduler::new(&mut engine, tokenizer, args.slots, args.context, args.threshold)?;
    scheduler.warm(ChatTemplateService::prompt(tokenizer, &[Message::new(Role::User, "Write a haiku about Rust.")], args.effort.effort()).legacy()?)?;
    listen(scheduler)
}
