use std::sync::Arc;

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::application::services::decoding::prompt_reading::prompt_reading_service::PromptReadingService;
use crate::application::services::decoding::speculation::speculation_service::SpeculationService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::journal::journal_service::JournalService;
use crate::application::services::journal::validation::journal_schema::JournalSchema;
use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::profile::profile_service::ProfileService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::application::usecases::bench::validation::bench_schema::{Point, SpeculativePoint};
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::{CycleRows, Requests};
use crate::domain::decoding::decoding_types::{CycleTime, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::settings::bench_settings_types::BenchSettings;
use crate::domain::text::chat_types::{Effort, Message, Role};

pub const TASKS: [&str; 16] = [
    "Write a Python function that reverses the words of a sentence.",
    "Explain what a Rust lifetime is in two sentences.",
    "Write a SQL query that counts the orders of each customer.",
    "Write a TypeScript type for a paginated API response.",
    "Fix this bug: `for i in range(len(xs)): xs.remove(xs[i])`.",
    "Write a bash command that finds the ten largest files in a folder.",
    "Write a unit test for a function that adds two integers.",
    "Rename the variable `x` to something clearer: `x = price * quantity`.",
    "Write a Go function that checks whether a string is a palindrome.",
    "Explain the difference between a process and a thread in two sentences.",
    "Write a regular expression that matches an ISO 8601 date.",
    "Write a JavaScript function that debounces another function.",
    "Write a Dockerfile for a small Python web service.",
    "Explain what a database index is in two sentences.",
    "Write a C function that swaps two integers through pointers.",
    "Write a git command that lists the files changed in the last commit.",
];

pub struct BenchUseCase<'a> {
    settings: BenchSettings,
    weights: &'a WeightsService,
    clock: Arc<dyn ClockServiceInterface>,
    console: &'a dyn ConsoleServiceInterface,
    journal: JournalService<'a>,
}

impl<'a> BenchUseCase<'a> {
    pub fn new(
        settings: BenchSettings,
        weights: &'a WeightsService,
        clock: Arc<dyn ClockServiceInterface>,
        console: &'a dyn ConsoleServiceInterface,
        journal: JournalService<'a>,
    ) -> Self {
        Self { settings, weights, clock, console, journal }
    }

    fn read(engine: &mut impl DecoderServiceInterface, prompts: &[Vec<u32>], streams: usize, speculative: bool) -> Result<Vec<u32>, AppError> {
        let mut next = vec![0; streams];
        let mut reader = PromptReadingService::default();
        for (s, prompt) in prompts.iter().cycle().take(streams).enumerate() {
            engine.reset(s)?;
            next[s] = reader.read(engine, s, prompt, false)?;
            if speculative {
                engine.record_accept(s, &[next[s]]);
            }
        }
        Ok(next)
    }

    fn plain<A: GpuInfrastructureInterface>(
        engine: &mut DecoderService<'_, A>,
        clock: &dyn ClockServiceInterface,
        prompts: &[Vec<u32>],
        streams: usize,
        tokens: usize,
    ) -> Result<(f64, CycleTime, Vec<u32>), AppError> {
        let mut next = Self::read(engine, prompts, streams, false)?;
        let mut total = CycleTime::default();
        let begun = clock.now();
        for _ in 0..tokens {
            let rows: CycleRows = next.iter().copied().enumerate().collect();
            let (time, tokens) = engine.cycle(&rows, false, Heads::Last)?;
            total += time;
            next.copy_from_slice(tokens);
        }
        Ok((clock.seconds_since(begun), total, next))
    }

    /// Speculative decoding of `streams` streams at once: one draft call proposes a block for
    /// each stream, one target cycle verifies them all, and each stream keeps its agreed prefix.
    /// All streams stay active until the first one has `tokens` tokens, as in a server whose
    /// slots stay full.
    fn speculative<A: GpuInfrastructureInterface>(
        engine: &mut DecoderService<'_, A>,
        clock: &dyn ClockServiceInterface,
        prompts: &[Vec<u32>],
        streams: usize,
        tokens: usize,
        threshold: f32,
        profile: bool,
    ) -> Result<SpeculativePoint, AppError> {
        let mut next = Self::read(engine, prompts, streams, true)?;
        engine.profile(profile);
        let mut produced = vec![1usize; streams];
        let (mut cycles, mut verified) = (0usize, 0usize);
        let (mut drafting, mut verifying, mut verifying_gpu, mut verifying_inputs, mut keeping) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let begun = clock.now();
        let mut speculation = SpeculationService::default();
        while produced.iter().all(|&p| p < tokens) {
            let requests: Requests = next.iter().copied().enumerate().collect();
            let time = speculation.step(engine, &requests, threshold, Some(clock))?;
            drafting += time.draft();
            verifying += time.verify();
            keeping += time.commit();
            verifying_gpu += time.cycle().gpu();
            verifying_inputs += time.cycle().inputs();
            verified += speculation.rows();
            for (s, tokens) in speculation.fresh() {
                next[s] = tokens[tokens.len() - 1];
                produced[s] += tokens.len();
            }
            cycles += 1;
        }
        let seconds = clock.seconds_since(begun);
        let total: usize = produced.iter().map(|&p| p - 1).sum();
        Ok(SpeculativePoint::new(
            streams,
            (engine.half_experts(), engine.half_dense()),
            threshold,
            tokens,
            (total, verified, cycles),
            seconds,
            [drafting, verifying, verifying_gpu, verifying_inputs, keeping],
        ))
    }

    pub fn execute<O: ModelOpenerServiceInterface>(&self, mut tools: EngineTools<'_, O>) -> Result<(), AppError>
    where
        O::Adapter: GpuInfrastructureInterface,
    {
        let target_file = tools.target();
        let tokenizer = tools.tokenizer();
        let opener = tools.opener();
        let args = &self.settings;
        let clock = &self.clock;
        let console = self.console;
        let prompts: Vec<Vec<u32>> = TASKS
            .iter()
            .map(|t| ChatTemplateService::prompt(tokenizer, &[Message::new(Role::User, (*t).to_owned())], Effort::Off))
            .collect::<Result<_, AppError>>()?;
        let slots = args.streams().iter().copied().max().unwrap_or(1).min(VERIFY_ROWS);
        let context = (prompts.iter().map(Vec::len).max().unwrap_or(0) + args.tokens() + 2 * D_BLOCK).next_multiple_of(256);
        let file = args.engine().draft().map(|dir| opener.open_draft(dir, !args.engine().draft_bf16())).transpose()?;
        let slots = if file.is_some() { slots.min(VERIFY_ROWS / D_BLOCK) } else { slots };
        let captures = file.as_ref().map_or_default(|f| f.config().targets().to_vec());
        let loader = ModelLoadingService::new(self.weights, target_file, Arc::clone(clock), slots, context);
        let mut engine = loader.load(GpuService::new(opener.adapter()?, tools.recorder()), Vec::new(), captures, |_| ())?;
        engine.set_half_experts(!args.engine().exact());
        engine.set_half_dense(!args.engine().exact());
        if let Some(rows) = args.tile_rows() {
            engine.set_tile_rows(rows);
        }
        if let Some(file) = file.as_deref() {
            loader.draft(&mut engine, file, args.engine().draft_vocab())?;
            for &streams in args.streams() {
                let thresholds =
                    if args.threshold().is_empty() { vec![Proposal::default_threshold(streams.clamp(1, slots))] } else { args.threshold().to_vec() };
                for &threshold in &thresholds {
                    let point = Self::speculative(&mut engine, clock.as_ref(), &prompts, streams.clamp(1, slots), args.tokens(), threshold, false)?;
                    console.out_line(&point.report())?;
                    self.journal.record(args.journal(), JournalSchema::entry("bench-speculative", &point))?;
                    if args.profile() > 0 {
                        let point = Self::speculative(&mut engine, clock.as_ref(), &prompts, streams.clamp(1, slots), args.profile(), threshold, true)?;
                        ProfileService::new(console).finish(engine.profile(false), point.cycles())?;
                    }
                }
            }
            return Ok(());
        }
        if !args.skip().is_empty() {
            for &streams in args.streams() {
                for (skipped, labels) in args.skip() {
                    engine.skip(labels.clone());
                    let (_, total, _) = Self::plain(&mut engine, clock.as_ref(), &prompts, streams.clamp(1, slots), args.tokens())?;
                    console
                        .out_line(&format!("{streams} streams, without {skipped:<28}: GPU {:6.2} ms per cycle", total.gpu() * 1e3 / args.tokens() as f64))?;
                }
            }
            return Ok(());
        }
        for &streams in args.streams() {
            let streams = streams.clamp(1, slots);
            let (seconds, total, mut next) = Self::plain(&mut engine, clock.as_ref(), &prompts, streams, args.tokens())?;
            let point = Point::new(streams, (engine.half_experts(), engine.half_dense()), args.tokens(), seconds, total);
            console.out_line(&point.report())?;
            self.journal.record(args.journal(), JournalSchema::entry("bench", &point))?;
            if args.profile() > 0 {
                engine.profile(true);
                for _ in 0..args.profile() {
                    let rows: CycleRows = next.iter().copied().enumerate().collect();
                    next.copy_from_slice(engine.cycle(&rows, false, Heads::Last)?.1);
                }
                ProfileService::new(console).finish(engine.profile(false), args.profile())?;
            }
        }
        Ok(())
    }
}
