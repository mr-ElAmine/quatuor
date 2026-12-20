//! `quatuor run`: greedy generation with the GPU engine, optionally checked layer by layer
//! against the CPU reference.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};

use super::prompt::PromptArgs;
use super::tools::{LegacyOpener, LegacyTools};
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::domain::decoding::decoding_constants::DRAFT_VOCAB;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{CycleTime, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::legacy::engine::Engine;
use crate::legacy::engine::draft::Draft;

use crate::legacy::legacy_shim::LegacyShim;
use crate::legacy::model::target_file::Gguf;
use crate::legacy::reference::{Reference, argmax};
use crate::legacy::text::tokenizer::{Tokenizer, token};

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    #[command(flatten)]
    prompt: PromptArgs,
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    /// Positions of the stream's KV cache.
    #[arg(long, default_value_t = 2048)]
    context: usize,
    /// Compare each layer of the prompt's last row, the final hidden state and the greedy
    /// tokens with the CPU reference.
    #[arg(long)]
    check: bool,
    /// After the generation, profile this many more cycles kernel by kernel.
    #[arg(long, default_value_t = 0)]
    profile: usize,
    /// Profile the prompt's cycles kernel by kernel, from the second (the first loads the
    /// weights' pages).
    #[arg(long)]
    profile_prompt: bool,
    /// Count the distinct experts of runs of consecutive tokens, in the prompt and in the
    /// generated text, against independent random choices.
    #[arg(long)]
    routes: bool,
    /// Run every kernel in float: exact and slower. By default the expert kernels multiply in
    /// half precision and the dense matrix kernels decode their weights in half (on code and
    /// prose, 97.7 % of the greedy tokens unchanged, KL 0.004 nats).
    #[arg(long)]
    exact: bool,
    /// Folder of the DFlash2 draft: generate by speculative decoding, its blocks verified
    /// by the target.
    #[arg(long)]
    draft: Option<PathBuf>,
    /// The draft's vocabulary head keeps the tokens below this id and the control tokens
    /// (0 keeps them all).
    #[arg(long, default_value_t = DRAFT_VOCAB)]
    draft_vocab: usize,
    /// Keep the draft's matrices in bf16; by default they become Q8_0 (half the bytes).
    #[arg(long)]
    draft_bf16: bool,
    /// With a draft: verify only the leading drafted tokens whose probabilities, multiplied,
    /// stay at least this value (0 verifies all 7); by default, the one of
    /// `draft::default_threshold` for one stream.
    #[arg(long)]
    threshold: Option<f32>,
    /// Then generate again, verifying drafts of 7 tokens taken from the first generation,
    /// one of them made wrong in most cycles: the text must stay the same. Runs every kernel
    /// in float, as --exact.
    #[arg(long)]
    verify_test: bool,
    /// Lengths of the drafts of the verify test, in turn.
    #[arg(long, value_delimiter = ',', default_value = "0,1,2,3,4,5,6,7")]
    verify_lengths: Vec<usize>,
    /// Record every GPU event into this file, one JSON line each.
    #[arg(long)]
    record: Option<PathBuf>,
}

/// Greedy generation by speculative decoding: the draft proposes 7 tokens after the last
/// one, the target verifies them in one cycle, and the stream keeps the agreed prefix and
/// the target's next token.
fn speculate<A: GpuInfrastructureInterface>(
    engine: &mut Engine<'_, A>,
    draft: &mut Draft<'_, A>,
    tokenizer: &dyn TokenizerServiceInterface,
    clock: &dyn ClockServiceInterface,
    prompt: &[u32],
    max_tokens: usize,
    threshold: f32,
    quiet: bool,
) -> Result<usize> {
    let begun = clock.now();
    let mut next = 0;
    for (c, chunk) in prompt.chunks(MAX_ROWS).enumerate() {
        engine.prefetch(prompt, chunk_after(prompt.len(), c))?;
        let rows: Vec<(usize, u32)> = chunk.iter().map(|&t| (0, t)).collect();
        let (_, tokens) = engine.cycle(&rows, false, Heads::Last)?;
        draft.ingest(engine, &[(0, 0, rows.len())])?;
        next = *tokens.last().context("a cycle returns a token per row")?;
    }
    engine.record_accept(0, || vec![next]);
    eprintln!("prompt: {} tokens in {:.2} s", prompt.len(), clock.seconds_since(begun));
    let stops = [tokenizer.eos(), token(tokenizer, "<|endoftext|>")?];
    let mut out = vec![next];
    print!("{}", String::from_utf8_lossy(&tokenizer.decode(&[next], true)));
    let begun = clock.now();
    let (mut cycles, mut accepted_sum, mut verified) = (0usize, 0usize, 0usize);
    let (mut drafting, mut verifying, mut keeping) = (0.0, 0.0, 0.0);
    let mut histogram = [0usize; D_BLOCK];
    // Per tenth of the draft's probability: drafted tokens verified after an accepted prefix,
    // and how many of them the target accepted.
    let mut calibration = [(0usize, 0usize); 10];
    while out.len() < max_tokens && !stops.contains(&next) {
        let at = clock.now();
        let proposal = draft.propose(engine, &[(0, next)])?[0];
        let probabilities = proposal.probabilities();
        let proposal = &proposal.tokens()[..proposal.budget(threshold)];
        drafting += clock.seconds_since(at);
        let at = clock.now();
        let mut rows = vec![(0, next)];
        rows.extend(proposal.iter().map(|&t| (0, t)));
        verified += proposal.len();
        let (_, target) = engine.cycle(&rows, true, Heads::Every)?;
        verifying += clock.seconds_since(at);
        let at = clock.now();
        let accepted = proposal.iter().zip(&target).take_while(|(d, t)| d == t).count();
        engine.record_accept(0, || proposal[..accepted].iter().chain([&target[accepted]]).copied().collect());
        for (i, &p) in probabilities.iter().enumerate().take((accepted + 1).min(proposal.len())) {
            let bucket = &mut calibration[((p * 10.0) as usize).min(9)];
            bucket.0 += 1;
            bucket.1 += usize::from(i < accepted);
        }
        engine.commit(&[(0, accepted + 1)])?;
        draft.ingest(engine, &[(0, 0, accepted + 1)])?;
        keeping += clock.seconds_since(at);
        let mut fresh = proposal[..accepted].to_vec();
        fresh.push(target[accepted]);
        fresh.truncate(max_tokens - out.len());
        if let Some(stop) = fresh.iter().position(|t| stops.contains(t)) {
            fresh.truncate(stop + 1);
        }
        out.extend_from_slice(&fresh);
        next = *fresh.last().context("a cycle keeps a token")?;
        if !quiet {
            print!("{}", String::from_utf8_lossy(&tokenizer.decode(&fresh, true)));
            drop(std::io::stdout().flush());
        }
        cycles += 1;
        accepted_sum += accepted;
        histogram[accepted] += 1;
    }
    println!();
    let seconds = clock.seconds_since(begun);
    let per = |x: f64| x * 1e3 / cycles.max(1) as f64;
    eprintln!(
        "{} tokens: {:.1} tok/s; {} cycles, {:.2} tokens per cycle ({:.2} of {:.2} drafted tokens accepted); per cycle: draft {:.2} ms, verify {:.2} ms, commit and ingest {:.2} ms",
        out.len(),
        (out.len() - 1) as f64 / seconds,
        cycles,
        (out.len() - 1) as f64 / cycles.max(1) as f64,
        accepted_sum as f64 / cycles.max(1) as f64,
        verified as f64 / cycles.max(1) as f64,
        per(drafting),
        per(verifying),
        per(keeping)
    );
    eprintln!("accepted per cycle (0 to 7): {histogram:?}");
    let rates: Vec<String> = calibration
        .iter()
        .enumerate()
        .filter(|(_, c)| c.0 > 0)
        .map(|(i, c)| format!("p {:.1}-{:.1}: {}/{}", i as f32 / 10.0, (i + 1) as f32 / 10.0, c.1, c.0))
        .collect();
    eprintln!("accepted drafted tokens by probability: {}", rates.join(", "));
    Ok(cycles)
}

/// Generates `generated` again from `prompt`, through verified cycles whose drafts are the
/// next 7 tokens of `generated` with one made wrong at a varying place (none every fourth
/// cycle). Returns the tokens kept and the mean count accepted per cycle.
fn verify_test<A: GpuInfrastructureInterface>(
    engine: &mut Engine<'_, A>,
    prompt: &[u32],
    generated: &[u32],
    vocab: u32,
    lengths: &[usize],
) -> Result<(Vec<u32>, f64)> {
    engine.reset(0)?;
    for chunk in prompt.chunks(MAX_ROWS) {
        let rows: Vec<(usize, u32)> = chunk.iter().map(|&t| (0, t)).collect();
        engine.cycle(&rows, false, Heads::Last)?;
    }
    let mut kept = vec![generated[0]];
    let (mut cycles, mut accepted_sum) = (0usize, 0usize);
    while kept.len() < generated.len() {
        let i = kept.len() - 1;
        let length = lengths[cycles % lengths.len()].min(D_BLOCK - 1);
        let mut draft: Vec<u32> = (1..=length).map(|k| generated.get(i + k).copied().unwrap_or(0)).collect();
        if cycles % 4 != 3 && length > 0 {
            let wrong = (cycles * 5 + 2) % length;
            draft[wrong] = (draft[wrong] + 1) % vocab;
        }
        let mut rows = vec![(0, kept[i])];
        rows.extend(draft.iter().map(|&t| (0, t)));
        let (_, target) = engine.cycle(&rows, true, Heads::Every)?;
        let accepted = draft.iter().zip(&target).take_while(|(d, t)| d == t).count();
        engine.commit(&[(0, accepted + 1)])?;
        kept.extend_from_slice(&draft[..accepted]);
        kept.push(target[accepted]);
        cycles += 1;
        accepted_sum += accepted;
    }
    kept.truncate(generated.len());
    Ok((kept, accepted_sum as f64 / cycles.max(1) as f64))
}

/// The experts of each token, layer by layer: `[token][layer][expert]`.
type Routes = Vec<Vec<Vec<u32>>>;

fn record_routes<A: GpuInfrastructureInterface>(engine: &Engine<'_, A>, rows: usize, layers: usize, routes: &mut Routes) {
    for t in 0..rows {
        routes.push((0..layers).map(|il| engine.routes(il, t)).collect());
    }
}

/// The positions of the prompt chunk after chunk `c` of a prompt of `len` tokens (empty
/// past its end).
fn chunk_after(len: usize, c: usize) -> std::ops::Range<usize> {
    ((c + 1) * MAX_ROWS).min(len)..((c + 2) * MAX_ROWS).min(len)
}

/// For runs of `width` consecutive tokens: the mean count of distinct experts per layer,
/// and that of independent uniform choices of `used` experts among `experts`.
fn distinct_experts(routes: &Routes, width: usize, experts: usize, used: usize) -> (f64, f64) {
    let (mut sum, mut count) = (0.0, 0usize);
    for run in routes.chunks_exact(width) {
        for il in 0..run[0].len() {
            let mut seen = vec![false; experts];
            for token in run {
                for &e in &token[il] {
                    seen[e as usize] = true;
                }
            }
            sum += seen.iter().filter(|&&s| s).count() as f64;
            count += 1;
        }
    }
    let random = experts as f64 * (1.0 - (1.0 - used as f64 / experts as f64).powi(width as i32));
    (sum / count.max(1) as f64, random)
}

fn print_routes(what: &str, routes: &Routes, experts: usize, used: usize) {
    for width in [2, 4, 8, 16] {
        if routes.len() >= width {
            let (mean, random) = distinct_experts(routes, width, experts, used);
            println!(
                "{what}: runs of {width:2} tokens use {mean:6.1} distinct experts per layer ({random:6.1} if independent, {:5.1} % of the pairs)",
                100.0 * mean / (width * used) as f64
            );
        }
    }
}

/// The largest difference between two vectors and the largest magnitude of the first.
fn difference(cpu: &[f32], gpu: &[f32]) -> (f32, f32) {
    let diff = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    (diff, cpu.iter().map(|v| v.abs()).fold(0.0, f32::max))
}

/// `run` on the command line: V1's tools, then the generation.
pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    let recorder = shim.recorder(args.record.as_deref())?;
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = Tokenizer::from_vocabulary(gguf.target_file().vocabulary())?;
    generate(args, shim, LegacyTools { recorder, target_file: gguf.target_file(), gguf: Some(&gguf), tokenizer: &tokenizer, opener: shim })
}

/// The generation of `run` with the tools its caller built: the clock and the weights service come from `shim`.
pub fn generate<O: LegacyOpener>(args: &Args, shim: &LegacyShim, tools: LegacyTools<'_, O>) -> Result<()> {
    let LegacyTools { recorder, target_file, gguf, tokenizer, opener } = tools;
    let clock = shim.clock();
    let prompt = args.prompt.tokens(tokenizer)?;
    let config = target_file.config();
    let taps: Vec<usize> = if args.check { (0..config.layers()).collect() } else { Vec::new() };
    let started = clock.now();
    let draft_file = args.draft.as_deref().map(|dir| opener.open_draft(dir, !args.draft_bf16)).transpose()?;
    let captures = draft_file.as_ref().map(|file| file.config().targets().to_vec()).unwrap_or_default();
    let mut engine =
        Engine::new(GpuService::new(opener.adapter()?, recorder), shim, target_file, 1, args.context, taps.clone(), captures, |line| eprint!("{line}"))?;
    // The check compares with the exact CPU reference, and the verify test compares cycles of
    // 2 to 8 rows with cycles of one: in half precision, their kernels round differently and
    // can flip a near tie.
    let exact = args.exact || args.check || args.verify_test;
    engine.set_half_experts(!exact);
    engine.set_half_dense(!exact);
    eprintln!("\rweights: {:.2} GB on the GPU, loaded in {:.1} s", engine.weight_bytes() as f64 / 1e9, clock.seconds_since(started));

    if let Some(file) = draft_file {
        let started = clock.now();
        let mut draft = Draft::open(file.as_ref(), &engine, 1, args.context, args.draft_vocab)?;
        eprintln!("draft: {:.2} GB on the GPU, loaded in {:.1} s", draft.weight_bytes(&engine) as f64 / 1e9, clock.seconds_since(started));
        let threshold = args.threshold.unwrap_or_else(|| Proposal::default_threshold(1));
        speculate(&mut engine, &mut draft, tokenizer, clock.as_ref(), &prompt, args.max_tokens, threshold, false)?;
        if args.profile > 0 {
            engine.reset(0)?;
            draft.reset(0);
            engine.profile(true);
            let cycles = speculate(&mut engine, &mut draft, tokenizer, clock.as_ref(), &prompt, args.max_tokens.min(args.profile * 4), threshold, true)?;
            print_profile(engine.profile(false).context("the profile was on")?, cycles);
        }
        return Ok(());
    }

    let begun = clock.now();
    let (mut gpu, mut inputs, mut encode, mut next, mut last_rows) = (0.0, 0.0, 0.0, 0, 0);
    let (mut prompt_routes, mut generated_routes) = (Routes::new(), Routes::new());
    // The prompt profile takes the full cycles after the first, which waits for the pages of
    // the weights: its cycles are comparable from one build to another.
    let mut profile = None;
    for (c, chunk) in prompt.chunks(MAX_ROWS).enumerate() {
        if args.profile_prompt && c == 1 {
            engine.profile(true);
        }
        if chunk.len() < MAX_ROWS && profile.is_none() {
            profile = engine.profile(false);
        }
        // The next chunk's table rows come from the disk while the GPU runs this one.
        engine.prefetch(&prompt, chunk_after(prompt.len(), c))?;
        let rows: Vec<(usize, u32)> = chunk.iter().map(|&t| (0, t)).collect();
        let (time, tokens) = engine.cycle(&rows, false, Heads::Last)?;
        if args.routes {
            record_routes(&engine, rows.len(), config.layers(), &mut prompt_routes);
        }
        gpu += time.gpu();
        inputs += time.inputs();
        encode += time.encode();
        next = *tokens.last().context("a cycle returns a token per row")?;
        last_rows = rows.len();
    }
    engine.record_accept(0, || vec![next]);
    if let Some(profile) = profile.or_else(|| engine.profile(false)) {
        print_profile(profile, (prompt.len() / MAX_ROWS).saturating_sub(1).max(1));
    }
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.2} s on the GPU, inputs {:.2} s, encoding {:.2} s)",
        prompt.len(),
        clock.seconds_since(begun),
        gpu,
        inputs,
        encode
    );

    let e = config.embd();
    let mut reference_hidden = Vec::new();
    let mut reference = None;
    if args.check {
        let mut model = Reference::new(gguf.context("the check reads the target's GGUF shards")?, taps.clone())?;
        let hidden = model.forward(&prompt)?;
        let t = prompt.len() - 1;
        let gpu_taps = engine.taps(last_rows - 1);
        for (k, &layer) in taps.iter().enumerate() {
            let cpu = &model.taps.values[(t * taps.len() + k) * e..][..e];
            let (diff, scale) = difference(cpu, &gpu_taps[k * e..(k + 1) * e]);
            println!("layer {layer:2}: max |diff| {diff:.3e}, relative {:.3e}", diff / scale);
        }
        reference_hidden = hidden[t * e..].to_vec();
        let (diff, scale) = difference(&reference_hidden, engine.hidden(last_rows - 1));
        println!("final hidden: max |diff| {diff:.3e}, relative {:.3e}", diff / scale);
        reference = Some(model);
    }

    let stops = [tokenizer.eos(), token(tokenizer, "<|endoftext|>")?];
    let mut out = vec![next];
    print!("{}", String::from_utf8_lossy(&tokenizer.decode(&[next], true)));
    let begun = clock.now();
    let mut total = CycleTime::default();
    while out.len() < args.max_tokens && !stops.contains(&next) {
        let (time, tokens) = engine.cycle(&[(0, next)], false, Heads::Last)?;
        if args.routes {
            record_routes(&engine, 1, config.layers(), &mut generated_routes);
        }
        total += time;
        next = tokens[0];
        engine.record_accept(0, || vec![next]);
        out.push(next);
        print!("{}", String::from_utf8_lossy(&tokenizer.decode(&[next], true)));
        drop(std::io::stdout().flush());
    }
    println!();
    let steps = (out.len() - 1).max(1) as f64;
    eprintln!(
        "{} tokens: {:.1} tok/s, {:.2} ms per cycle: inputs {:.2}, encoding {:.2}, wait {:.2} of which GPU {:.2}",
        out.len(),
        steps / clock.seconds_since(begun),
        clock.seconds_since(begun) * 1e3 / steps,
        total.inputs() * 1e3 / steps,
        total.encode() * 1e3 / steps,
        total.wait() * 1e3 / steps,
        total.gpu() * 1e3 / steps
    );

    if args.verify_test {
        let (kept, mean) = verify_test(&mut engine, &prompt, &out, config.vocab() as u32, &args.verify_lengths)?;
        let same = kept.iter().zip(&out).take_while(|(a, b)| a == b).count();
        println!("verify test: {same} of {} tokens as generated, {mean:.2} draft tokens accepted per cycle", out.len());
        if same < out.len() {
            println!("verified: {}", String::from_utf8_lossy(&tokenizer.decode(&kept, true)));
        }
    }

    if args.routes {
        print_routes("prompt", &prompt_routes, config.moe().experts(), config.moe().used());
        print_routes("generated", &generated_routes, config.moe().experts(), config.moe().used());
    }

    if args.profile > 0 {
        engine.profile(true);
        for _ in 0..args.profile {
            let (_, tokens) = engine.cycle(&[(0, next)], false, Heads::Last)?;
            next = tokens[0];
        }
        print_profile(engine.profile(false).context("the profile was on")?, args.profile);
    }

    if let Some(mut model) = reference {
        let mut last = reference_hidden;
        let mut cpu_tokens = Vec::new();
        while cpu_tokens.len() < out.len() {
            let token = argmax(&model.logits(&last)?) as u32;
            cpu_tokens.push(token);
            if stops.contains(&token) {
                break;
            }
            last = model.forward(&[token])?;
        }
        let same = out.iter().zip(&cpu_tokens).take_while(|(a, b)| a == b).count();
        println!("greedy tokens: {same} of {} identical to the reference", out.len());
        if same < out.len() {
            println!("reference: {}", String::from_utf8_lossy(&tokenizer.decode(&cpu_tokens, true)));
        }
    }
    Ok(())
}

/// Prints a profile of `cycles` cycles, the most costly label first.
pub fn print_profile(profile: std::collections::BTreeMap<String, (usize, f64)>, cycles: usize) {
    let total: f64 = profile.values().map(|&(_, s)| s).sum();
    let mut lines: Vec<_> = profile.into_iter().collect();
    lines.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    println!("profile of {cycles} cycles, {:.2} ms of GPU per cycle:", total * 1e3 / cycles as f64);
    for (label, (count, seconds)) in lines {
        let per_cycle = seconds * 1e3 / cycles as f64;
        println!("{per_cycle:8.3} ms {:5.1} %  {:5} x {:7.1} us  {label}", 100.0 * seconds / total, count / cycles, seconds * 1e6 / count as f64);
    }
}
