use crate::application::services::model::draft::draft_loader_service::DraftLoaderService;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::domain::decoding::draft_types::{DraftSnapshot, Proposal};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::legacy::engine::Engine;
use crate::legacy::legacy_shim::LegacyResult;
use anyhow::Result;
pub struct Draft<'a, A: GpuInfrastructureInterface> {
    model: DraftModelService<'a, A>,
}
impl<'a, A: GpuInfrastructureInterface> Draft<'a, A> {
    pub fn open(file: &'a dyn DraftFileServiceInterface, engine: &Engine<'_, A>, slots: usize, context: usize, vocab: usize) -> Result<Self> {
        let model = DraftLoaderService::new(engine.weights_service(), engine.target_file())
            .load(&engine.gpu().borrow(), engine.settled(), file, slots, context, vocab)
            .legacy()?;
        Ok(Self { model })
    }

    pub fn weight_bytes(&self, engine: &Engine<'_, A>) -> usize {
        self.model.weight_bytes(&engine.gpu.borrow())
    }
    pub fn reset(&mut self, slot: usize) {
        self.model.reset(slot);
    }
    pub fn snapshot(&self, engine: &Engine<'_, A>, slot: usize, kv: bool) -> DraftSnapshot {
        self.model.snapshot(&engine.gpu.borrow(), engine.settled(), slot, kv)
    }
    pub fn restore(&mut self, engine: &Engine<'_, A>, slot: usize, snapshot: &DraftSnapshot) {
        self.model.restore(&engine.gpu.borrow(), engine.settled(), slot, snapshot);
    }
    pub fn ingest(&mut self, engine: &Engine<'_, A>, entries: &[(usize, usize, usize)]) -> Result<()> {
        self.model.ingest(&mut engine.gpu.borrow_mut(), &engine.target, entries).legacy()
    }
    pub fn propose(&mut self, engine: &Engine<'_, A>, requests: &[(usize, u32)]) -> Result<Vec<Proposal>> {
        Ok(self.model.propose(&mut engine.gpu.borrow_mut(), &engine.target, requests).legacy()?.to_vec())
    }
}
