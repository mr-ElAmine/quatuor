use std::sync::Arc;

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::serving::queue::queue_service::{JobInbox, QueueService};
use crate::application::services::serving::scheduler::scheduler_service::SchedulerService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::clock::clock_types::Instant;
use crate::domain::http::http_types::{RequestHandler, ServerWork};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::domain::interface::services::server_service_interface::ServerServiceInterface;
use crate::domain::settings::serve_settings_types::ServeSettings;
use crate::domain::text::chat_types::{Message, Role};

pub struct ServeUseCase<'a> {
    settings: &'a ServeSettings,
    weights: &'a WeightsService,
    clock: Arc<dyn ClockServiceInterface>,
    console: &'a dyn ConsoleServiceInterface,
}

impl<'a> ServeUseCase<'a> {
    pub fn new(
        settings: &'a ServeSettings,
        weights: &'a WeightsService,
        clock: Arc<dyn ClockServiceInterface>,
        console: &'a dyn ConsoleServiceInterface,
    ) -> Self {
        Self { settings, weights, clock, console }
    }

    pub fn execute<O: ModelOpenerServiceInterface>(
        &self,
        mut tools: EngineTools<'_, O>,
        listen: impl FnOnce(QueueService, JobInbox, SchedulerService<'_, DecoderService<'_, O::Adapter>>) -> Result<(), AppError>,
    ) -> Result<(), AppError>
    where
        O::Adapter: GpuInfrastructureInterface,
    {
        let args = self.settings;
        let recorder = tools.recorder();
        let target_file = tools.target();
        let tokenizer = tools.tokenizer();
        let opener = tools.opener();
        let draft_file = opener.open_draft(args.draft(), !args.draft_bf16())?;
        let captures = draft_file.config().targets().to_vec();
        let loader = ModelLoadingService::new(self.weights, target_file, Arc::clone(&self.clock), args.server().slots(), args.server().context());
        let mut progress = Ok(());
        let mut engine = loader.load(GpuService::new(opener.adapter()?, recorder), Vec::new(), captures, |line| {
            if progress.is_ok() {
                progress = self.console.err(line);
            }
        })?;
        progress?;
        engine.set_half_experts(!args.exact());
        engine.set_half_dense(!args.exact());
        loader.draft(&mut engine, draft_file.as_ref(), args.draft_vocab())?;
        let mut scheduler =
            SchedulerService::new(&mut engine, self.clock.as_ref(), tokenizer, args.server().slots(), args.server().context(), args.server().threshold())?;
        scheduler.warm(ChatTemplateService::prompt(tokenizer, &[Message::new(Role::User, "Write a haiku about Rust.")], args.server().effort())?)?;
        let (jobs, inbox) = QueueService::open();
        listen(jobs, inbox, scheduler)
    }

    pub fn listen(&self, server: &dyn ServerServiceInterface, started: Instant, handler: &RequestHandler<'_>, work: ServerWork<'_>) -> Result<(), AppError> {
        let args = self.settings.server();
        let ready = || {
            self.console.err_line(&format!(
                "\rready in {:.1} s: http://127.0.0.1:{}/v1/chat/completions, {} streams of {} positions",
                self.clock.seconds_since(started),
                args.port(),
                args.slots(),
                args.context()
            ))
        };
        server.serve(args.port(), Box::new(ready), handler, work)
    }
}
