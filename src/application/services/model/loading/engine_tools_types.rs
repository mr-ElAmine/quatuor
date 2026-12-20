use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;

pub struct EngineTools<'a, O: ModelOpenerServiceInterface> {
    recorder: Option<GpuRecorderService>,
    target_file: &'a dyn TargetFileServiceInterface,
    gguf: Option<&'a TargetFileService>,
    tokenizer: &'a dyn TokenizerServiceInterface,
    opener: &'a O,
}

impl<'a, O: ModelOpenerServiceInterface> EngineTools<'a, O> {
    pub fn new(
        recorder: Option<GpuRecorderService>,
        target_file: &'a dyn TargetFileServiceInterface,
        gguf: Option<&'a TargetFileService>,
        tokenizer: &'a dyn TokenizerServiceInterface,
        opener: &'a O,
    ) -> Self {
        Self { recorder, target_file, gguf, tokenizer, opener }
    }

    pub fn recorder(&mut self) -> Option<GpuRecorderService> {
        self.recorder.take()
    }

    pub fn target(&self) -> &'a dyn TargetFileServiceInterface {
        self.target_file
    }

    pub fn reference(&self) -> Option<&'a TargetFileService> {
        self.gguf
    }

    pub fn tokenizer(&self) -> &'a dyn TokenizerServiceInterface {
        self.tokenizer
    }

    pub fn opener(&self) -> &'a O {
        self.opener
    }
}
