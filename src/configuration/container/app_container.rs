use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use crate::application::services::infrastructure::clock::clock_service::ClockService;
use crate::application::services::infrastructure::console::console_service::ConsoleService;
use crate::application::services::infrastructure::files::files_service::FilesService;
use crate::application::services::infrastructure::gguf::gguf_service::GgufService;
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::mmap::mmap_service::MmapService;
use crate::application::services::infrastructure::parallel::parallel_service::ParallelService;
use crate::application::services::infrastructure::random::random_service::RandomService;
use crate::application::services::infrastructure::server::server_service::ServerService;
use crate::application::services::infrastructure::tensor_file::tensor_file_service::TensorFileService;
use crate::application::services::infrastructure::tokenizer::tokenizer_service::TokenizerService;
use crate::application::services::journal::journal_service::JournalService;
use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::application::services::model::draft_file::draft_file_service::DraftFileService;
use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::usecases::agree::agree_use_case::AgreeUseCase;
use crate::application::usecases::bench::bench_use_case::BenchUseCase;
use crate::application::usecases::check::check_use_case::CheckUseCase;
use crate::application::usecases::inspect::inspect_use_case::InspectUseCase;
use crate::application::usecases::lab::lab_use_case::LabUseCase;
use crate::application::usecases::reference::reference_use_case::ReferenceUseCase;
use crate::application::usecases::run::run_use_case::RunUseCase;
use crate::application::usecases::serve::serve_use_case::ServeUseCase;
use crate::application::usecases::tokenize::tokenize_use_case::TokenizeUseCase;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::domain::interface::services::server_service_interface::ServerServiceInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::model::model_vocabulary_types::TokenizerVocabulary;
use crate::domain::settings::engine_settings_types::EngineSettings;
use crate::entrypoints::api::api_root::api_root_entrypoint::ApiRootEntrypoint;
use crate::entrypoints::cli::cli_root::cli_root_entrypoint::Command;
use crate::infrastructure::clock::std_time::std_time_infrastructure::StdTimeInfrastructure;
use crate::infrastructure::console::std_io::std_io_infrastructure::StdIoInfrastructure;
use crate::infrastructure::files::std_fs::std_fs_infrastructure::StdFsInfrastructure;
use crate::infrastructure::gguf::v1_reader::v1_reader_infrastructure::V1ReaderInfrastructure;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::infrastructure::mmap::memmap2::memmap2_infrastructure::Memmap2Infrastructure;
use crate::infrastructure::parallel::rayon::rayon_infrastructure::RayonInfrastructure;
use crate::infrastructure::random::rand::rand_infrastructure::RandInfrastructure;
use crate::infrastructure::server::tiny_http::tiny_http_infrastructure::TinyHttpInfrastructure;
use crate::infrastructure::tensor_file::safetensors::safetensors_infrastructure::SafetensorsInfrastructure;
use crate::infrastructure::tokenizer::byte_bpe::byte_bpe_infrastructure::ByteBpeInfrastructure;

/// The composition root: it builds each tool once and hands it to its consumers.
pub struct AppContainer {
    clock: Arc<dyn ClockServiceInterface>,
    files: Arc<dyn FilesServiceInterface>,
    gguf: Arc<dyn GgufServiceInterface>,
    tensor_files: Arc<dyn TensorFileServiceInterface>,
    model_config: ModelConfigService,
    weights: WeightsService,
    server: Arc<dyn ServerServiceInterface>,
    parallel: Arc<dyn ParallelServiceInterface>,
    console: Arc<dyn ConsoleServiceInterface>,
}

impl AppContainer {
    pub fn build() -> Self {
        let console = Arc::new(ConsoleService::new(Arc::new(StdIoInfrastructure)));
        let clock = Arc::new(ClockService::new(Arc::new(StdTimeInfrastructure::default())));
        let files: Arc<dyn FilesServiceInterface> = Arc::new(FilesService::new(Arc::new(StdFsInfrastructure)));
        let mmap: Arc<dyn MmapServiceInterface> = Arc::new(MmapService::new(Arc::new(Memmap2Infrastructure)));
        let gguf: Arc<dyn GgufServiceInterface> = Arc::new(GgufService::new(Arc::new(V1ReaderInfrastructure), Arc::clone(&files), Arc::clone(&mmap)));
        let tensor_files = Arc::new(TensorFileService::new(Arc::new(SafetensorsInfrastructure), mmap));

        let parallel = Arc::new(ParallelService::new(Arc::new(RayonInfrastructure)));
        let server = Arc::new(ServerService::new(Arc::new(TinyHttpInfrastructure)));
        Self::new(clock, files, gguf, tensor_files, server, parallel, console)
    }

    pub fn new(
        clock: Arc<dyn ClockServiceInterface>,
        files: Arc<dyn FilesServiceInterface>,
        gguf: Arc<dyn GgufServiceInterface>,
        tensor_files: Arc<dyn TensorFileServiceInterface>,
        server: Arc<dyn ServerServiceInterface>,
        parallel: Arc<dyn ParallelServiceInterface>,
        console: Arc<dyn ConsoleServiceInterface>,
    ) -> Self {
        let model_config = ModelConfigService::new(Arc::clone(&gguf));
        let weights = WeightsService::new(Arc::clone(&parallel));
        Self { clock, files, gguf, tensor_files, model_config, weights, server, parallel, console }
    }

    pub fn tokenizer(vocabulary: &TokenizerVocabulary) -> Result<TokenizerService, AppError> {
        let adapter =
            ByteBpeInfrastructure::new(vocabulary.model(), vocabulary.pre(), vocabulary.tokens(), vocabulary.types(), vocabulary.merges(), vocabulary.eos())?;
        Ok(TokenizerService::new(adapter))
    }

    pub fn journal(&self) -> JournalService<'_> {
        JournalService::new(&*self.clock, &*self.files)
    }

    pub fn server(&self) -> &dyn ServerServiceInterface {
        &*self.server
    }

    pub fn console(&self) -> &dyn ConsoleServiceInterface {
        &*self.console
    }

    /// The clock, for the engine's profile.
    pub fn clock(&self) -> Arc<dyn ClockServiceInterface> {
        Arc::clone(&self.clock)
    }

    pub fn parallel(&self) -> &dyn ParallelServiceInterface {
        &*self.parallel
    }

    pub fn weights(&self) -> &WeightsService {
        &self.weights
    }

    pub fn models(&self) -> ModelAccessService<'_> {
        ModelAccessService::new(&*self.gguf, &self.model_config, &*self.tensor_files, &*self.files, Self::tokenizer)
    }

    /// The draft's folder `dir`: its config.json and its safetensors file, `Q8_0` where V1 quantizes with `quantize`.
    pub fn draft_file(&self, dir: &Path, quantize: bool) -> Result<DraftFileService, AppError> {
        DraftFileService::open(self.files.as_ref(), self.tensor_files.as_ref(), &FilePath::new(dir.to_path_buf()), quantize)
    }

    /// The recorder of `--record`, writing to `path`, when the option is given.
    fn recorder(&self, path: Option<&Path>) -> Result<Option<GpuRecorderService>, AppError> {
        let Some(path) = path else {
            return Ok(None);
        };
        let writer = self.files.create_writer(&FilePath::new(path.to_path_buf()))?;
        Ok(Some(GpuRecorderService::new(writer)))
    }

    fn engine(&self, settings: &EngineSettings) -> Result<(Option<GpuRecorderService>, TargetFileService, TokenizerService), AppError> {
        let recorder = self.recorder(settings.record())?;
        let (file, tokenizer) = self.models().open(settings.target())?;
        Ok((recorder, file, tokenizer))
    }

    /// Connects the selected command to the services it needs. Each arm keeps the opening order of V1.
    pub fn execute(&self, command: Command) -> Result<(), AppError> {
        match command {
            Command::Inspect(entry) => InspectUseCase::new(entry.into_settings(), self.models(), self.console()).execute(),
            Command::Tokenize(entry) => TokenizeUseCase::new(entry.into_settings(), self.models()).execute(self.console()),
            Command::Check(entry) => CheckUseCase::new(entry.into_settings(), self.models(), self.parallel()).execute(self.console()),
            Command::Reference(entry) => ReferenceUseCase::new(entry.into_settings(), self.models(), self.console(), self.parallel(), self.clock()).execute(),
            Command::Agree(entry) => {
                AgreeUseCase::new(entry.into_settings()?, self.models(), self.console(), self.clock(), self.weights()).execute(|| self.adapter())
            }
            Command::Lab(entry) => {
                let random = RandomService::new(Box::new(RandInfrastructure));
                LabUseCase::new(entry.into_settings(), self.models(), self.console(), self.clock(), self.weights(), self.journal(), &random)
                    .execute(GpuService::new(self.adapter()?, None))
            }
            Command::Run(entry) => {
                let args = entry.into_settings();
                let (recorder, gguf, tokenizer) = self.engine(args.engine())?;
                let tools = EngineTools::new(recorder, &gguf, Some(&gguf), &tokenizer, self);
                RunUseCase::new(args, self.weights(), self.clock(), self.console(), self.parallel()).execute(tools)
            }
            Command::Bench(entry) => {
                let args = entry.into_settings();
                let (recorder, gguf, tokenizer) = self.engine(args.engine())?;
                let tools = EngineTools::new(recorder, &gguf, None, &tokenizer, self);
                BenchUseCase::new(args, self.weights(), self.clock(), self.console(), self.journal()).execute(tools)
            }
            Command::Serve(entry) => {
                let args = entry.into_settings()?;
                let recorder = self.recorder(args.record())?;
                let clock = self.clock();
                let started = clock.now();
                let (gguf, tokenizer) = self.models().open(args.target())?;
                let tools = EngineTools::new(recorder, &gguf, None, &tokenizer, self);
                let serving = ServeUseCase::new(&args, self.weights(), self.clock(), self.console());
                serving.execute(tools, |jobs, inbox, scheduler| {
                    let api = ApiRootEntrypoint::new(args.server(), &tokenizer, &*clock, jobs, self.console());
                    serving.listen(self.server(), started, &|exchange| api.handle(exchange), Box::new(move || scheduler.run(&inbox)))
                })
            }
        }
    }

    /// The exit code of a command: 0, or 1 after its error report on stderr.
    pub fn exit_code(console: &dyn ConsoleServiceInterface, result: Result<(), AppError>) -> ExitCode {
        let Err(error) = result else {
            return ExitCode::SUCCESS;
        };
        match console.err_line(&error.report_block()) {
            // When stderr itself fails there is nowhere left to report: the exit code still says failure.
            Ok(()) | Err(_) => ExitCode::FAILURE,
        }
    }
}

impl ModelOpenerServiceInterface for AppContainer {
    type Adapter = Objc2MetalInfrastructure;

    fn open_draft(&self, dir: &Path, quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>, AppError> {
        Ok(Box::new(self.draft_file(dir, quantize)?))
    }

    fn adapter(&self) -> Result<Objc2MetalInfrastructure, AppError> {
        Objc2MetalInfrastructure::new()
    }
}
