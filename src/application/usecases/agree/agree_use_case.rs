use std::sync::Arc;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::usecases::agree::agreement_error_code::AGREEMENT_SHORT_TEXT;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::settings::agree_settings_types::AgreeSettings;

/// The sums over the rows read.
#[derive(Default)]
struct Tally {
    rows: usize,
    same: usize,
    exact_right: usize,
    lossy_right: usize,
    divergence: f64,
    most: f64,
}

pub struct AgreeUseCase<'a> {
    settings: AgreeSettings,
    models: ModelAccessService<'a>,
    console: &'a dyn ConsoleServiceInterface,
    clock: Arc<dyn ClockServiceInterface>,
    weights: &'a WeightsService,
}

impl<'a> AgreeUseCase<'a> {
    pub fn new(
        settings: AgreeSettings,
        models: ModelAccessService<'a>,
        console: &'a dyn ConsoleServiceInterface,
        clock: Arc<dyn ClockServiceInterface>,
        weights: &'a WeightsService,
    ) -> Self {
        Self { settings, models, console, clock, weights }
    }

    pub fn execute<A: GpuInfrastructureInterface>(&self, adapter: impl FnOnce() -> Result<A, AppError>) -> Result<(), AppError> {
        let args = &self.settings;
        let console = self.console;
        let (gguf, tokenizer) = self.models.open(args.target())?;
        let context = (args.tokens() + args.rows()).next_multiple_of(256);
        let loader = ModelLoadingService::new(self.weights, &gguf, Arc::clone(&self.clock), 2, context);
        let mut engine = loader.load(GpuService::new(adapter()?, None), Vec::new(), Vec::new(), |_| ())?;
        if let Some(rows) = args.tile_rows() {
            engine.set_tile_rows(rows);
        }
        let mut tally = Tally::default();
        for path in args.text() {
            let text = self.models.text(path)?;
            let mut tokens = tokenizer.encode(&text, false)?;
            tokens.truncate(args.tokens() + 1);
            if tokens.len() <= 1 {
                return Err(AppError::new(AGREEMENT_SHORT_TEXT, format!("{} has fewer than two tokens", path.display())));
            }
            engine.reset(0)?;
            engine.reset(1)?;
            for (c, chunk) in tokens[..tokens.len() - 1].chunks(args.rows()).enumerate() {
                engine.set_half_experts(false);
                engine.set_half_dense(false);
                let (_, exact) = engine.cycle(&chunk.iter().map(|&t| (0, t)).collect::<Vec<_>>(), false, Heads::Every)?;
                let exact = exact.to_vec();
                let reference: Vec<Vec<f32>> = (0..chunk.len()).map(|t| Self::log_softmax(engine.logits(t))).collect();
                engine.set_half_experts(args.half_experts());
                engine.set_half_dense(args.half_dense());
                let (_, lossy) = engine.cycle(&chunk.iter().map(|&t| (1, t)).collect::<Vec<_>>(), false, Heads::Every)?;
                let lossy = lossy.to_vec();
                for (t, p) in reference.iter().enumerate() {
                    let q = Self::log_softmax(engine.logits(t));
                    let divergence: f64 = p.iter().zip(&q).map(|(&lp, &lq)| f64::from(lp.exp()) * f64::from(lp - lq)).sum();
                    let next = tokens[c * args.rows() + t + 1];
                    tally.rows += 1;
                    tally.same += usize::from(exact[t] == lossy[t]);
                    tally.exact_right += usize::from(exact[t] == next);
                    tally.lossy_right += usize::from(lossy[t] == next);
                    tally.divergence += divergence;
                    tally.most = tally.most.max(divergence);
                }
            }
        }
        let share = |count: usize| 100.0 * count as f64 / tally.rows as f64;
        console.out_line(&format!(
            "{} rows: same greedy token {:.2} %; text's token guessed {:.2} % exact, {:.2} % lossy; KL mean {:.5}, max {:.4} nats",
            tally.rows,
            share(tally.same),
            share(tally.exact_right),
            share(tally.lossy_right),
            tally.divergence / tally.rows as f64,
            tally.most
        ))?;
        Ok(())
    }

    /// The natural logarithms of the softmax of `logits`.
    fn log_softmax(logits: &[f32]) -> Vec<f32> {
        let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|&l| f64::from(l - most).exp()).sum();
        let shift = most + sum.ln() as f32;
        logits.iter().map(|&l| l - shift).collect()
    }
}
