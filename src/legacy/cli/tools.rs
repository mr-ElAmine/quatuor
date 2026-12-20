//! What `run`, `bench` and `serve` take from their caller: the command line passes V1's tools, the GPU-free replay
//! passes doubles (`src/legacy/cli/test/`).

use std::path::Path;

use anyhow::Result;

use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::gpu::metal;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;

/// The tools a command builds first, in V1's order: the recorder, the target's files, the tokenizer; and the opener of
/// the tools V1 makes after them (after the prompt, for a command that reads one).
pub struct LegacyTools<'a, O: LegacyOpener> {
    /// `--record`'s recorder, writing where the caller chose.
    pub recorder: Option<GpuRecorderService>,
    pub target_file: &'a dyn TargetFileServiceInterface,
    /// The target's GGUF shards themselves, for the CPU reference of `run --check`; the replay has none.
    pub gguf: Option<&'a Gguf>,
    pub tokenizer: &'a dyn TokenizerServiceInterface,
    pub opener: &'a O,
}

/// The tools V1 makes later, each where V1 makes it: the draft folder's files, then the GPU.
pub trait LegacyOpener {
    type Adapter: GpuInfrastructureInterface;

    /// The draft folder `dir`: its `config.json` and its safetensors file, `Q8_0` where V1 quantizes with `quantize`.
    fn open_draft(&self, dir: &Path, quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>>;

    /// The GPU adapter of the engine.
    fn adapter(&self) -> Result<Self::Adapter>;
}

impl LegacyOpener for LegacyShim {
    type Adapter = Objc2MetalInfrastructure;

    fn open_draft(&self, dir: &Path, quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>> {
        Ok(Box::new(self.draft_file(dir, quantize).legacy()?))
    }

    fn adapter(&self) -> Result<Objc2MetalInfrastructure> {
        metal()
    }
}
