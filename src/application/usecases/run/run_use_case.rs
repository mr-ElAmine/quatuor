use std::sync::Arc;

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::application::services::decoding::prompt_reading::prompt_reading_service::PromptReadingService;
use crate::application::services::decoding::speculation::speculation_service::SpeculationService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::application::services::model::reference::reference_model_service::ReferenceModelService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::profile::profile_service::ProfileService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::application::usecases::run::run_error_code::{RUN_EMPTY, RUN_MISSING_TARGET};
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{CycleTime, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::settings::run_settings_types::RunSettings;

/// The experts of each token, layer by layer: `[token][layer][expert]`.
type Routes = Vec<Vec<Vec<u32>>>;

pub struct RunUseCase<'a> {
    settings: RunSettings,
    weights: &'a WeightsService,
    clock: Arc<dyn ClockServiceInterface>,
    console: &'a dyn ConsoleServiceInterface,
    parallel: &'a dyn ParallelServiceInterface,
}

impl<'a> RunUseCase<'a> {
    pub fn new(
        settings: RunSettings,
        weights: &'a WeightsService,
        clock: Arc<dyn ClockServiceInterface>,
        console: &'a dyn ConsoleServiceInterface,
        parallel: &'a dyn ParallelServiceInterface,
    ) -> Self {
        Self { settings, weights, clock, console, parallel }
    }

    fn begin(&self, tokenizer: &dyn TokenizerServiceInterface, next: u32) -> Result<([u32; 2], Vec<u32>), AppError> {
        let stops = [tokenizer.eos(), ChatTemplateService::token(tokenizer, "<|endoftext|>")?];
        let out = vec![next];
        self.console.out(&String::from_utf8_lossy(&tokenizer.decode(&[next], true)))?;
        Ok((stops, out))
    }

    /// Greedy generation by speculative decoding: the draft proposes 7 tokens after the last
    /// one, the target verifies them in one cycle, and the stream keeps the agreed prefix and
    /// the target's next token.
    fn speculate<A: GpuInfrastructureInterface>(
        &self,
        engine: &mut DecoderService<'_, A>,
        tokenizer: &dyn TokenizerServiceInterface,
        prompt: &[u32],
        max_tokens: usize,
        threshold: f32,
        quiet: bool,
    ) -> Result<usize, AppError> {
        let clock = self.clock.as_ref();
        let console = self.console;
        let begun = clock.now();
        let mut next = PromptReadingService::default().read(engine, 0, prompt, true)?;
        let mut speculation = SpeculationService::default();
        engine.record_accept(0, &[next]);
        console.err_line(&format!("prompt: {} tokens in {:.2} s", prompt.len(), clock.seconds_since(begun)))?;
        let (stops, mut out) = self.begin(tokenizer, next)?;
        let begun = clock.now();
        let (mut cycles, mut accepted_sum, mut verified) = (0usize, 0usize, 0usize);
        let (mut drafting, mut verifying, mut keeping) = (0.0, 0.0, 0.0);
        let mut histogram = [0usize; D_BLOCK];
        // Per tenth of the draft's probability: drafted tokens verified after an accepted prefix,
        // and how many of them the target accepted.
        let mut calibration = [(0usize, 0usize); 10];
        while out.len() < max_tokens && !stops.contains(&next) {
            let time = speculation.step(engine, &[(0, next)], threshold, Some(clock))?;
            let (tokens, probabilities) = speculation.first();
            let accepted = tokens.len() - 1;
            drafting += time.draft();
            verifying += time.verify();
            keeping += time.commit();
            verified += probabilities.len();
            for (i, &p) in probabilities.iter().enumerate().take((accepted + 1).min(probabilities.len())) {
                let bucket = &mut calibration[((p * 10.0) as usize).min(9)];
                bucket.0 += 1;
                bucket.1 += usize::from(i < accepted);
            }
            let fresh = &tokens[..tokens.len().min(max_tokens - out.len())];
            let fresh = &fresh[..fresh.iter().position(|t| stops.contains(t)).map_or(fresh.len(), |i| i + 1)];
            out.extend_from_slice(fresh);
            next = *fresh.last().or_fail(RUN_EMPTY, || String::from("a cycle keeps a token"))?;
            if !quiet {
                console.out(&String::from_utf8_lossy(&tokenizer.decode(fresh, true)))?;
                console.flush_out()?;
            }
            cycles += 1;
            accepted_sum += accepted;
            histogram[accepted] += 1;
        }
        console.out_line("")?;
        let seconds = clock.seconds_since(begun);
        let per = |x: f64| x * 1e3 / cycles.max(1) as f64;
        console.err_line(&format!(
            "{} tokens: {:.1} tok/s; {} cycles, {:.2} tokens per cycle \
             ({:.2} of {:.2} drafted tokens accepted); per cycle: draft {:.2} ms, \
             verify {:.2} ms, commit and ingest {:.2} ms",
            out.len(),
            (out.len() - 1) as f64 / seconds,
            cycles,
            (out.len() - 1) as f64 / cycles.max(1) as f64,
            accepted_sum as f64 / cycles.max(1) as f64,
            verified as f64 / cycles.max(1) as f64,
            per(drafting),
            per(verifying),
            per(keeping)
        ))?;
        console.err_line(&format!("accepted per cycle (0 to 7): {histogram:?}"))?;
        let rates: Vec<String> = calibration
            .iter()
            .enumerate()
            .filter(|(_, c)| c.0 > 0)
            .map(|(i, c)| format!("p {:.1}-{:.1}: {}/{}", i as f32 / 10.0, (i + 1) as f32 / 10.0, c.1, c.0))
            .collect();
        console.err_line(&format!("accepted drafted tokens by probability: {}", rates.join(", ")))?;
        Ok(cycles)
    }

    /// Generates `generated` again from `prompt`, through verified cycles whose drafts are the
    /// next 7 tokens of `generated` with one made wrong at a varying place (none every fourth
    /// cycle). Returns the tokens kept and the mean count accepted per cycle.
    fn verify_test<A: GpuInfrastructureInterface>(
        engine: &mut DecoderService<'_, A>,
        prompt: &[u32],
        generated: &[u32],
        vocab: u32,
        lengths: &[usize],
    ) -> Result<(Vec<u32>, f64), AppError> {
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
            let accepted = draft.iter().zip(target).take_while(|(d, t)| d == t).count();
            let bonus = target[accepted];
            engine.commit(&[(0, accepted + 1)])?;
            kept.extend_from_slice(&draft[..accepted]);
            kept.push(bonus);
            cycles += 1;
            accepted_sum += accepted;
        }
        kept.truncate(generated.len());
        Ok((kept, accepted_sum as f64 / cycles.max(1) as f64))
    }

    fn record_routes<A: GpuInfrastructureInterface>(engine: &DecoderService<'_, A>, rows: usize, layers: usize, routes: &mut Routes) {
        for t in 0..rows {
            routes.push((0..layers).map(|il| engine.routes(il, t).collect()).collect());
        }
    }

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

    fn print_routes(console: &dyn ConsoleServiceInterface, what: &str, routes: &Routes, experts: usize, used: usize) -> Result<(), AppError> {
        for width in [2, 4, 8, 16] {
            if routes.len() >= width {
                let (mean, random) = Self::distinct_experts(routes, width, experts, used);
                console.out_line(&format!(
                    "{what}: runs of {width:2} tokens use {mean:6.1} distinct experts per layer ({random:6.1} if independent, {:5.1} % of the pairs)",
                    100.0 * mean / (width * used) as f64
                ))?;
            }
        }
        Ok(())
    }

    /// The largest difference between two vectors and the largest magnitude of the first.
    fn difference(cpu: &[f32], gpu: &[f32]) -> (f32, f32) {
        let diff = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        (diff, cpu.iter().map(|v| v.abs()).fold(0.0, f32::max))
    }

    pub fn execute<O: ModelOpenerServiceInterface>(&self, mut tools: EngineTools<'_, O>) -> Result<(), AppError>
    where
        O::Adapter: GpuInfrastructureInterface,
    {
        let args = &self.settings;
        let clock = &self.clock;
        let console = self.console;
        let recorder = tools.recorder();
        let target_file = tools.target();
        let tokenizer = tools.tokenizer();
        let opener = tools.opener();
        let prompt = ChatTemplateService::tokens(tokenizer, args.prompt())?;
        let config = target_file.config();
        let taps: Vec<usize> = if args.checks().check() { (0..config.layers()).collect() } else { Vec::new() };
        let started = clock.now();
        let draft_file = args.engine().draft().map(|dir| opener.open_draft(dir, !args.engine().draft_bf16())).transpose()?;
        let captures = draft_file.as_ref().map_or_default(|file| file.config().targets().to_vec());
        let loader = ModelLoadingService::new(self.weights, target_file, Arc::clone(clock), 1, args.context());
        let mut progress = Ok(());
        let mut engine = loader.load(GpuService::new(opener.adapter()?, recorder), taps.clone(), captures, |line| {
            if progress.is_ok() {
                progress = console.err(line);
            }
        })?;
        progress?;
        // The check compares with the exact CPU reference, and the verify test compares cycles of
        // 2 to 8 rows with cycles of one: in half precision, their kernels round differently and
        // can flip a near tie.
        let exact = args.engine().exact() || args.checks().check() || args.checks().verification().is_some();
        engine.set_half_experts(!exact);
        engine.set_half_dense(!exact);
        console.err_line(&format!("\rweights: {:.2} GB on the GPU, loaded in {:.1} s", engine.weight_bytes() as f64 / 1e9, clock.seconds_since(started)))?;

        if let Some(file) = draft_file.as_deref() {
            let started = clock.now();
            let draft_bytes = loader.draft(&mut engine, file, args.engine().draft_vocab())?;
            console.err_line(&format!("draft: {:.2} GB on the GPU, loaded in {:.1} s", draft_bytes as f64 / 1e9, clock.seconds_since(started)))?;
            let threshold = args.threshold().unwrap_or_else(|| Proposal::default_threshold(1));
            self.speculate(&mut engine, tokenizer, &prompt, args.max_tokens(), threshold, false)?;
            if args.checks().profile() > 0 {
                engine.reset(0)?;

                engine.profile(true);
                let cycles = self.speculate(&mut engine, tokenizer, &prompt, args.max_tokens().min(args.checks().profile() * 4), threshold, true)?;
                ProfileService::new(console).finish(engine.profile(false), cycles)?;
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
            if args.checks().profile_prompt() && c == 1 {
                engine.profile(true);
            }
            if chunk.len() < MAX_ROWS && profile.is_none() {
                profile = engine.profile(false);
            }
            // The next chunk's table rows come from the disk while the GPU runs this one.
            engine.prefetch(&prompt, PromptReadingService::chunk_after(prompt.len(), c))?;
            let rows: Vec<(usize, u32)> = chunk.iter().map(|&t| (0, t)).collect();
            let (time, tokens) = engine.cycle(&rows, false, Heads::Last)?;
            next = *tokens.last().or_fail(RUN_EMPTY, || String::from("a cycle returns a token per row"))?;
            if args.checks().routes() {
                Self::record_routes(&engine, rows.len(), config.layers(), &mut prompt_routes);
            }
            gpu += time.gpu();
            inputs += time.inputs();
            encode += time.encode();

            last_rows = rows.len();
        }
        engine.record_accept(0, &[next]);
        if let Some(profile) = profile.or_else(|| engine.profile(false)) {
            ProfileService::new(console).print(profile, (prompt.len() / MAX_ROWS).saturating_sub(1).max(1))?;
        }
        console.err_line(&format!(
            "prompt: {} tokens in {:.2} s ({:.2} s on the GPU, inputs {:.2} s, encoding {:.2} s)",
            prompt.len(),
            clock.seconds_since(begun),
            gpu,
            inputs,
            encode
        ))?;

        let e = config.embd();
        let mut reference_hidden = Vec::new();
        let mut reference = None;
        if args.checks().check() {
            let mut model = ReferenceModelService::new(
                tools.reference().or_fail(RUN_MISSING_TARGET, || String::from("the check reads the target's GGUF shards"))?,
                self.parallel,
                taps.clone(),
            );
            let hidden = model.forward(&prompt)?;
            let t = prompt.len() - 1;
            let gpu_taps = engine.taps(last_rows - 1);
            for (k, &layer) in taps.iter().enumerate() {
                let cpu = &model.taps()[(t * taps.len() + k) * e..][..e];
                let (diff, scale) = Self::difference(cpu, &gpu_taps[k * e..(k + 1) * e]);
                console.out_line(&format!("layer {layer:2}: max |diff| {diff:.3e}, relative {:.3e}", diff / scale))?;
            }
            reference_hidden = hidden[t * e..].to_vec();
            let (diff, scale) = Self::difference(&reference_hidden, engine.hidden(last_rows - 1));
            console.out_line(&format!("final hidden: max |diff| {diff:.3e}, relative {:.3e}", diff / scale))?;
            reference = Some(model);
        }

        let (stops, mut out) = self.begin(tokenizer, next)?;
        let begun = clock.now();
        let mut total = CycleTime::default();
        while out.len() < args.max_tokens() && !stops.contains(&next) {
            let (time, tokens) = engine.cycle(&[(0, next)], false, Heads::Last)?;
            next = tokens[0];
            if args.checks().routes() {
                Self::record_routes(&engine, 1, config.layers(), &mut generated_routes);
            }
            total += time;
            engine.record_accept(0, &[next]);
            out.push(next);
            console.out(&String::from_utf8_lossy(&tokenizer.decode(&[next], true)))?;
            console.flush_out()?;
        }
        console.out_line("")?;
        let steps = (out.len() - 1).max(1) as f64;
        console.err_line(&format!(
            "{} tokens: {:.1} tok/s, {:.2} ms per cycle: inputs {:.2}, encoding {:.2}, wait {:.2} of which GPU {:.2}",
            out.len(),
            steps / clock.seconds_since(begun),
            clock.seconds_since(begun) * 1e3 / steps,
            total.inputs() * 1e3 / steps,
            total.encode() * 1e3 / steps,
            total.wait() * 1e3 / steps,
            total.gpu() * 1e3 / steps
        ))?;

        if let Some(lengths) = args.checks().verification() {
            let (kept, mean) = Self::verify_test(&mut engine, &prompt, &out, config.vocab() as u32, lengths)?;
            let same = kept.iter().zip(&out).take_while(|(a, b)| a == b).count();
            console.out_line(&format!("verify test: {same} of {} tokens as generated, {mean:.2} draft tokens accepted per cycle", out.len()))?;
            if same < out.len() {
                console.out_line(&format!("verified: {}", String::from_utf8_lossy(&tokenizer.decode(&kept, true))))?;
            }
        }

        if args.checks().routes() {
            Self::print_routes(console, "prompt", &prompt_routes, config.moe().experts(), config.moe().used())?;
            Self::print_routes(console, "generated", &generated_routes, config.moe().experts(), config.moe().used())?;
        }

        if args.checks().profile() > 0 {
            engine.profile(true);
            for _ in 0..args.checks().profile() {
                let (_, tokens) = engine.cycle(&[(0, next)], false, Heads::Last)?;
                next = tokens[0];
            }
            ProfileService::new(console).finish(engine.profile(false), args.checks().profile())?;
        }

        if let Some(model) = reference {
            self.compare(model, reference_hidden, &out, &stops, tokenizer)?;
        }
        Ok(())
    }

    fn compare(
        &self,
        mut model: ReferenceModelService<'_>,
        reference_hidden: Vec<f32>,
        out: &[u32],
        stops: &[u32],
        tokenizer: &dyn TokenizerServiceInterface,
    ) -> Result<(), AppError> {
        let console = self.console;
        let mut last = reference_hidden;
        let mut cpu_tokens = Vec::new();
        while cpu_tokens.len() < out.len() {
            let token = ReferenceModelService::argmax(&model.logits(&last)?) as u32;
            cpu_tokens.push(token);
            if stops.contains(&token) {
                break;
            }
            last = model.forward(&[token])?;
        }
        let same = out.iter().zip(&cpu_tokens).take_while(|(a, b)| a == b).count();
        console.out_line(&format!("greedy tokens: {same} of {} identical to the reference", out.len()))?;
        if same < out.len() {
            console.out_line(&format!("reference: {}", String::from_utf8_lossy(&tokenizer.decode(&cpu_tokens, true))))?;
        }
        Ok(())
    }
}
