use std::path::Path;

use crate::application::services::infrastructure::tokenizer::tokenizer_service::TokenizerService;
use crate::application::services::model::access::model_access_error_code::MODEL_ACCESS_TEXT;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::model::model_vocabulary_types::TokenizerVocabulary;

pub struct ModelAccessService<'a> {
    gguf: &'a dyn GgufServiceInterface,
    config: &'a ModelConfigService,
    tensors: &'a dyn TensorFileServiceInterface,
    files: &'a dyn FilesServiceInterface,
    tokenizer: fn(&TokenizerVocabulary) -> Result<TokenizerService, AppError>,
}

impl<'a> ModelAccessService<'a> {
    pub fn new(
        gguf: &'a dyn GgufServiceInterface,
        config: &'a ModelConfigService,
        tensors: &'a dyn TensorFileServiceInterface,
        files: &'a dyn FilesServiceInterface,
        tokenizer: fn(&TokenizerVocabulary) -> Result<TokenizerService, AppError>,
    ) -> Self {
        Self { gguf, config, tensors, files, tokenizer }
    }

    pub fn target(&self, dir: &Path) -> Result<TargetFileService, AppError> {
        TargetFileService::open(self.gguf, self.config, &FilePath::new(dir.to_path_buf()))
    }

    pub fn open(&self, dir: &Path) -> Result<(TargetFileService, TokenizerService), AppError> {
        let file = self.target(dir)?;
        let tokenizer = (self.tokenizer)(file.vocabulary())?;
        Ok((file, tokenizer))
    }

    pub fn tensors(&self) -> &dyn TensorFileServiceInterface {
        self.tensors
    }

    pub fn read(&self, path: &Path) -> Result<Vec<u8>, AppError> {
        self.files.read(&FilePath::new(path.to_path_buf()))
    }

    pub fn write(&self, path: &Path, data: &[u8]) -> Result<(), AppError> {
        self.files.write(&FilePath::new(path.to_path_buf()), data)
    }

    pub fn text(&self, path: &Path) -> Result<String, AppError> {
        String::from_utf8(self.read(path)?).or_fail(MODEL_ACCESS_TEXT, || format!("cannot read {}", path.display()))
    }
}
