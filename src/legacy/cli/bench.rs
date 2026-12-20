//! `quatuor bench`: decode throughput of the GPU engine with several streams at once.

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Serialize;

use super::tools::{LegacyOpener, LegacyTools};
use crate::application::services::decoding::prompt_reading::prompt_reading_service::PromptReadingService;
use crate::application::services::decoding::speculation::speculation_service::SpeculationService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::domain::decoding::decoding_constants::DRAFT_VOCAB;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::{CycleRows, Requests};

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::domain::decoding::decoding_types::{CycleTime, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::legacy::legacy_shim::LegacyResult;

use crate::legacy::lab::journal;
use crate::legacy::legacy_shim::LegacyShim;
use crate::legacy::model::target_file::Gguf;
use crate::legacy::text::chat::{self, Effort, Message, Role};
use crate::legacy::text::tokenizer::Tokenizer;

/// Short coding tasks, one per stream: as many as the streams of a speculative cycle, so
/// that no two streams generate the same rows (they would share all their experts).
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

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    /// Stream counts to measure: at most 128, or 16 with a draft.
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,6,8")]
    streams: Vec<usize>,
    /// Tokens each stream generates.
    #[arg(long, default_value_t = 64)]
    tokens: usize,
    /// After each measure, profile this many more cycles kernel by kernel.
    #[arg(long, default_value_t = 0)]
    profile: usize,
    /// Append the results to this journal.
    #[arg(long, default_value = "mesures/journal.jsonl")]
    journal: PathBuf,
    /// Run every kernel in float: exact and slower. By default the expert kernels multiply in
    /// half precision and the dense matrix kernels decode their weights in half (on code and
    /// prose, 97.7 % of the greedy tokens unchanged, KL 0.004 nats).
    #[arg(long)]
    exact: bool,
    /// Folder of the DFlash2 draft: decode by speculative decoding, at most 16 streams (a
    /// verify cycle holds a draft block of 8 rows for each).
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Leave out the dispatches whose label contains one of these texts, one measure per
    /// item ("-" for none): what they cost (the generated tokens are then wrong).
    #[arg(long, value_delimiter = ',')]
    skip: Vec<String>,
    /// The draft's vocabulary head keeps the tokens below this id and the control tokens
    /// (0 keeps them all).
    #[arg(long, default_value_t = DRAFT_VOCAB)]
    draft_vocab: usize,
    /// Keep the draft's matrices in bf16; by default they become Q8_0 (half the bytes).
    #[arg(long)]
    draft_bf16: bool,
    /// With a draft: verify only the leading drafted tokens whose probabilities, multiplied,
    /// stay at least each of these values (0 verifies all 7); by default, the one of
    /// `draft::default_threshold` for each stream count.
    #[arg(long, value_delimiter = ',')]
    threshold: Vec<f32>,
    /// An option under test: the half expert kernels run on matrix tiles from this many rows
    /// per cycle (128 otherwise).
    #[arg(long)]
    tile_rows: Option<usize>,
    /// Record every GPU event into this file, one JSON line each.
    #[arg(long)]
    record: Option<PathBuf>,
}

#[derive(Serialize)]
struct SpeculativePoint {
    streams: usize,
    half_experts: bool,
    half_dense: bool,
    threshold: f32,
    tokens_per_stream: usize,
    total_tokens_per_second: f64,
    stream_tokens_per_second: f64,
    cycles: usize,
    tokens_per_stream_cycle: f64,
    rows_per_stream_cycle: f64,
    draft_milliseconds: f64,
    verify_milliseconds: f64,
    /// The GPU's own time of the verify cycle; the rest of the verify time is the CPU's.
    verify_gpu_milliseconds: f64,
    /// The part of the verify time before the encoding: the wait for the last commit, then
    /// the inputs written by the CPU (embeddings, PLE rows).
    verify_inputs_milliseconds: f64,
    commit_milliseconds: f64,
}

/// Plain decoding of `streams` streams at once: the cycle time and the GPU time per cycle.
fn plain<A: GpuInfrastructureInterface>(
    engine: &mut DecoderService<'_, A>,
    clock: &dyn ClockServiceInterface,
    prompts: &[Vec<u32>],
    streams: usize,
    tokens: usize,
) -> Result<(f64, f64)> {
    let mut next = vec![0; streams];
    let mut reader = PromptReadingService::default();
    for (s, prompt) in prompts.iter().cycle().take(streams).enumerate() {
        engine.reset(s).legacy()?;
        next[s] = reader.read(engine, s, prompt, false).legacy()?;
    }
    let mut gpu = 0.0;
    let begun = clock.now();
    for _ in 0..tokens {
        let rows: CycleRows = next.iter().copied().enumerate().collect();
        let (time, tokens) = engine.cycle(&rows, false, Heads::Last).legacy()?;
        gpu += time.gpu();
        next.copy_from_slice(tokens);
    }
    Ok((clock.seconds_since(begun) / tokens as f64, gpu / tokens as f64))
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
) -> Result<SpeculativePoint> {
    let mut next = vec![0; streams];
    let mut reader = PromptReadingService::default();
    for (s, prompt) in prompts.iter().cycle().take(streams).enumerate() {
        engine.reset(s).legacy()?;
        next[s] = reader.read(engine, s, prompt, false).legacy()?;
        engine.record_accept(s, &[next[s]]);
    }
    engine.profile(profile);
    let mut produced = vec![1usize; streams];
    let (mut cycles, mut verified) = (0usize, 0usize);
    let (mut drafting, mut verifying, mut verifying_gpu, mut verifying_inputs, mut keeping) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let begun = clock.now();
    let mut speculation = SpeculationService::default();
    while produced.iter().all(|&p| p < tokens) {
        let requests: Requests = next.iter().copied().enumerate().collect();
        let time = speculation.step(engine, &requests, threshold, Some(clock)).legacy()?;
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
    let per = |x: f64| x * 1e3 / cycles.max(1) as f64;
    let stream_cycles = (cycles * streams).max(1) as f64;
    Ok(SpeculativePoint {
        streams,
        half_experts: engine.half_experts(),
        half_dense: engine.half_dense(),
        threshold,
        tokens_per_stream: tokens,
        total_tokens_per_second: total as f64 / seconds,
        stream_tokens_per_second: total as f64 / seconds / streams as f64,
        cycles,
        tokens_per_stream_cycle: total as f64 / stream_cycles,
        rows_per_stream_cycle: verified as f64 / stream_cycles,
        draft_milliseconds: per(drafting),
        verify_milliseconds: per(verifying),
        verify_gpu_milliseconds: per(verifying_gpu),
        verify_inputs_milliseconds: per(verifying_inputs),
        commit_milliseconds: per(keeping),
    })
}

#[derive(Serialize)]
struct Point {
    streams: usize,
    half_experts: bool,
    half_dense: bool,
    tokens_per_stream: usize,
    total_tokens_per_second: f64,
    stream_tokens_per_second: f64,
    cycle_milliseconds: f64,
    gpu_milliseconds: f64,
    inputs_milliseconds: f64,
}

/// `bench` on the command line: V1's tools, then the measures.
pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    let recorder = shim.recorder(args.record.as_deref())?;
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = Tokenizer::from_vocabulary(gguf.target_file().vocabulary())?;
    measure(args, shim, LegacyTools { recorder, target_file: gguf.target_file(), gguf: None, tokenizer: &tokenizer, opener: shim })
}

/// The measures of `bench` with the tools its caller built: the clock, the journal and the weights service come from
/// `shim`.
pub fn measure<O: LegacyOpener>(args: &Args, shim: &LegacyShim, tools: LegacyTools<'_, O>) -> Result<()> {
    let LegacyTools { mut recorder, target_file, tokenizer, opener, .. } = tools;
    let clock = shim.clock();
    let prompts: Vec<Vec<u32>> =
        TASKS.iter().map(|t| chat::prompt(tokenizer, &[Message::new(Role::User, (*t).to_owned())], Effort::Off)).collect::<Result<_>>()?;
    let slots = args.streams.iter().copied().max().unwrap_or(1).min(VERIFY_ROWS);
    let context = (prompts.iter().map(Vec::len).max().unwrap_or(0) + args.tokens + 2 * D_BLOCK).next_multiple_of(256);
    if let Some(dir) = &args.draft {
        let slots = slots.min(VERIFY_ROWS / D_BLOCK);
        let file = opener.open_draft(dir, !args.draft_bf16)?;
        let loader = ModelLoadingService::new(shim.weights(), target_file, shim.clock(), slots, context);
        let mut engine = loader.load(GpuService::new(opener.adapter()?, recorder.take()), Vec::new(), file.config().targets().to_vec(), |_| ()).legacy()?;
        engine.set_half_experts(!args.exact);
        engine.set_half_dense(!args.exact);
        if let Some(rows) = args.tile_rows {
            engine.set_tile_rows(rows);
        }
        loader.draft(&mut engine, file.as_ref(), args.draft_vocab).legacy()?;
        for &streams in &args.streams {
            let thresholds = if args.threshold.is_empty() { vec![Proposal::default_threshold(streams.clamp(1, slots))] } else { args.threshold.clone() };
            for &threshold in &thresholds {
                let point = speculative(&mut engine, clock.as_ref(), &prompts, streams.clamp(1, slots), args.tokens, threshold, false)?;
                println!(
                    "{} streams, threshold {}: {:6.1} tok/s in all, {:5.1} per stream; per stream and cycle {:.2} tokens for {:.2} rows; per cycle: draft {:.1} ms, verify {:.1} ms (GPU {:.1}, inputs {:.1}), commit {:.1} ms",
                    point.streams,
                    point.threshold,
                    point.total_tokens_per_second,
                    point.stream_tokens_per_second,
                    point.tokens_per_stream_cycle,
                    point.rows_per_stream_cycle,
                    point.draft_milliseconds,
                    point.verify_milliseconds,
                    point.verify_gpu_milliseconds,
                    point.verify_inputs_milliseconds,
                    point.commit_milliseconds
                );
                journal::record(shim, &args.journal, "bench-speculative", &point)?;
                if args.profile > 0 {
                    let point = speculative(&mut engine, clock.as_ref(), &prompts, streams.clamp(1, slots), args.profile, threshold, true)?;
                    super::run::print_profile(engine.profile(false).context("the profile was on")?, point.cycles);
                }
            }
        }
        return Ok(());
    }
    let loader = ModelLoadingService::new(shim.weights(), target_file, shim.clock(), slots, context);
    let mut engine = loader.load(GpuService::new(opener.adapter()?, recorder.take()), Vec::new(), Vec::new(), |_| ()).legacy()?;
    engine.set_half_experts(!args.exact);
    engine.set_half_dense(!args.exact);
    if let Some(rows) = args.tile_rows {
        engine.set_tile_rows(rows);
    }
    if !args.skip.is_empty() {
        for &streams in &args.streams {
            for skipped in &args.skip {
                engine.skip(if skipped == "-" { Vec::new() } else { skipped.split('|').map(str::to_owned).collect() });
                let (_, gpu) = plain(&mut engine, clock.as_ref(), &prompts, streams.clamp(1, slots), args.tokens)?;
                println!("{streams} streams, without {skipped:<28}: GPU {:6.2} ms per cycle", gpu * 1e3);
            }
        }
        return Ok(());
    }
    for &streams in &args.streams {
        let streams = streams.clamp(1, slots);
        let mut next = vec![0; streams];
        let mut reader = PromptReadingService::default();
        for (s, prompt) in prompts.iter().cycle().take(streams).enumerate() {
            engine.reset(s).legacy()?;
            next[s] = reader.read(&mut engine, s, prompt, false).legacy()?;
        }
        let mut total = CycleTime::default();
        let begun = clock.now();
        for _ in 0..args.tokens {
            let rows: CycleRows = next.iter().copied().enumerate().collect();
            let (time, tokens) = engine.cycle(&rows, false, Heads::Last).legacy()?;
            total += time;
            next.copy_from_slice(tokens);
        }
        let seconds = clock.seconds_since(begun);
        let cycles = args.tokens as f64;
        let point = Point {
            half_experts: engine.half_experts(),
            half_dense: engine.half_dense(),
            streams,
            tokens_per_stream: args.tokens,
            total_tokens_per_second: streams as f64 * cycles / seconds,
            stream_tokens_per_second: cycles / seconds,
            cycle_milliseconds: seconds * 1e3 / cycles,
            gpu_milliseconds: total.gpu() * 1e3 / cycles,
            inputs_milliseconds: total.inputs() * 1e3 / cycles,
        };
        println!(
            "{streams} streams: {:6.1} tok/s in all, {:5.1} per stream; cycle {:6.2} ms, GPU {:6.2} ms, inputs {:5.2} ms",
            point.total_tokens_per_second, point.stream_tokens_per_second, point.cycle_milliseconds, point.gpu_milliseconds, point.inputs_milliseconds
        );
        journal::record(shim, &args.journal, "bench", &point)?;
        if args.profile > 0 {
            engine.profile(true);
            for _ in 0..args.profile {
                let rows: CycleRows = next.iter().copied().enumerate().collect();
                next.copy_from_slice(engine.cycle(&rows, false, Heads::Last).legacy()?.1);
            }
            super::run::print_profile(engine.profile(false).context("the profile was on")?, args.profile);
        }
    }
    Ok(())
}
