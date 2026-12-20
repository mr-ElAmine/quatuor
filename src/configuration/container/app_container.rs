use crate::application::services::infrastructure::server::server_service::ServerService;
use crate::application::services::infrastructure::tokenizer::tokenizer_service::TokenizerService;
use crate::domain::model::model_vocabulary_types::TokenizerVocabulary;
use crate::infrastructure::server::tiny_http::tiny_http_infrastructure::TinyHttpInfrastructure;
use crate::infrastructure::tokenizer::byte_bpe::byte_bpe_infrastructure::ByteBpeInfrastructure;
use std::process::ExitCode;
use std::sync::Arc;

use crate::application::services::infrastructure::clock::clock_service::ClockService;
use crate::application::services::infrastructure::console::console_service::ConsoleService;
use crate::application::services::infrastructure::files::files_service::FilesService;
use crate::application::services::infrastructure::gguf::gguf_service::GgufService;
use crate::application::services::infrastructure::mmap::mmap_service::MmapService;
use crate::application::services::infrastructure::parallel::parallel_service::ParallelService;
use crate::application::services::infrastructure::tensor_file::tensor_file_service::TensorFileService;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;
use crate::infrastructure::clock::std_time::std_time_infrastructure::StdTimeInfrastructure;
use crate::infrastructure::console::std_io::std_io_infrastructure::StdIoInfrastructure;
use crate::infrastructure::files::std_fs::std_fs_infrastructure::StdFsInfrastructure;
use crate::infrastructure::gguf::v1_reader::v1_reader_infrastructure::V1ReaderInfrastructure;
use crate::infrastructure::mmap::memmap2::memmap2_infrastructure::Memmap2Infrastructure;
use crate::infrastructure::parallel::rayon::rayon_infrastructure::RayonInfrastructure;
use crate::infrastructure::tensor_file::safetensors::safetensors_infrastructure::SafetensorsInfrastructure;
use crate::legacy::legacy_shim::LegacyShim;

/// The composition root: it builds each tool once and hands it to its consumers.
pub struct AppContainer {
    console: Arc<dyn ConsoleServiceInterface>,
    legacy: LegacyShim,
}

impl AppContainer {
    pub fn build() -> Self {
        let console = Arc::new(ConsoleService::new(Arc::new(StdIoInfrastructure)));
        let clock = Arc::new(ClockService::new(Arc::new(StdTimeInfrastructure::default())));
        let files: Arc<dyn FilesServiceInterface> = Arc::new(FilesService::new(Arc::new(StdFsInfrastructure)));
        let mmap: Arc<dyn MmapServiceInterface> = Arc::new(MmapService::new(Arc::new(Memmap2Infrastructure)));
        let gguf: Arc<dyn GgufServiceInterface> = Arc::new(GgufService::new(Arc::new(V1ReaderInfrastructure), Arc::clone(&files), Arc::clone(&mmap)));
        let tensor_files = Arc::new(TensorFileService::new(Arc::new(SafetensorsInfrastructure), mmap));
        let model_config = ModelConfigService::new(Arc::clone(&gguf));
        let parallel = Arc::new(ParallelService::new(Arc::new(RayonInfrastructure)));
        let server = Arc::new(ServerService::new(Arc::new(TinyHttpInfrastructure)));
        Self { console: console.clone(), legacy: LegacyShim::new(clock, files, gguf, tensor_files, model_config, server, parallel, console) }
    }

    pub fn tokenizer(vocabulary: &TokenizerVocabulary) -> Result<TokenizerService, AppError> {
        let adapter =
            ByteBpeInfrastructure::new(vocabulary.model(), vocabulary.pre(), vocabulary.tokens(), vocabulary.types(), vocabulary.merges(), vocabulary.eos())?;
        Ok(TokenizerService::new(adapter))
    }
    pub fn console(&self) -> &dyn ConsoleServiceInterface {
        self.console.as_ref()
    }

    /// The V1 command line, until its commands leave `src/legacy/`.
    pub fn legacy(&self) -> &LegacyShim {
        &self.legacy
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
