use std::sync::Arc;

use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::application::services::model::reference::reference_model_service::ReferenceModelService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::application::usecases::validation::output_schema::OutputSchema;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::settings::reference_settings_types::ReferenceSettings;

pub struct ReferenceUseCase<'a> {
    settings: ReferenceSettings,
    models: ModelAccessService<'a>,
    console: &'a dyn ConsoleServiceInterface,
    parallel: &'a dyn ParallelServiceInterface,
    clock: Arc<dyn ClockServiceInterface>,
}

impl<'a> ReferenceUseCase<'a> {
    pub fn new(
        settings: ReferenceSettings,
        models: ModelAccessService<'a>,
        console: &'a dyn ConsoleServiceInterface,
        parallel: &'a dyn ParallelServiceInterface,
        clock: Arc<dyn ClockServiceInterface>,
    ) -> Self {
        Self { settings, models, console, parallel, clock }
    }

    pub fn execute(&self) -> Result<(), AppError> {
        let args = &self.settings;
        let console = self.console;
        let (gguf, tokenizer) = self.models.open(args.target())?;
        let prompt = ChatTemplateService::tokens(&tokenizer, args.prompt())?;
        console.err_line(&format!("prompt: {} tokens", prompt.len()))?;
        let mut model = ReferenceModelService::new(&gguf, self.parallel, Vec::new());
        let stops = [tokenizer.eos(), ChatTemplateService::token(&tokenizer, "<|endoftext|>")?];
        let started = self.clock.now();
        let mut last = started;
        let mut steps = Vec::new();
        let tokens = ReferenceModelService::greedy(&mut model, &prompt, args.max_tokens(), &stops, |token, logits| {
            let now = self.clock.now();
            steps.push(now.seconds_since(last));
            last = now;
            if args.top() > 0 {
                let mut order: Vec<usize> = (0..logits.len()).collect();
                order.select_nth_unstable_by(args.top(), |&a, &b| logits[b].total_cmp(&logits[a]));
                order.truncate(args.top());
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                let best: Vec<String> =
                    order.iter().map(|&i| format!("{:?} {:.3}", String::from_utf8_lossy(&tokenizer.decode(&[i as u32], true)), logits[i])).collect();
                console.err_line(&format!("[{token}] {}", best.join(" | ")))?;
            } else {
                console.out(&String::from_utf8_lossy(&tokenizer.decode(&[token], true)))?;
                console.flush_out()?;
            }
            Ok(())
        })?;
        console.out_line("")?;
        console.out_line(&OutputSchema::json(&tokens)?)?;
        console.err_line(&format!(
            "prompt {:.1} s, then {:.2} s per token",
            steps.first().copied().unwrap_or(0.0),
            steps.iter().skip(1).sum::<f64>() / (steps.len().max(2) - 1) as f64
        ))?;
        Ok(())
    }
}
