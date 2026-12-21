use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::domain::decoding::draft_types::DraftSnapshot;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

impl<A: GpuInfrastructureInterface> DraftModelService<'_, A> {
    /// Forgets the stream of `slot`.
    pub fn reset(&mut self, slot: usize) {
        self.filled[slot] = 0;
    }

    /// Save a transferable prefix or protect the rows a local rewind could lose.
    pub fn snapshot(&self, gpu: &GpuService<A>, proof: &GpuSettled, slot: usize, kv: bool) -> DraftSnapshot {
        let filled = self.filled[slot];
        let mut snapshot = DraftSnapshot::new(filled, self.cache_rows, self.context, kv);
        let row = self.config.kv_heads() * self.config.head();
        snapshot.reserve_layers(self.config.layers() * row);
        for part in snapshot.parts(slot, self.config.layers(), self.cache_rows, row) {
            snapshot.append_layer(&gpu.read::<f32>(&self.keys, proof)[part.start..part.end], &gpu.read::<f32>(&self.values, proof)[part]);
        }
        snapshot
    }

    /// Resumes in `slot` the stream that `snapshot` closes (`Engine::restore`).
    pub fn restore(&mut self, gpu: &GpuService<A>, proof: &GpuSettled, slot: usize, snapshot: &DraftSnapshot) {
        let row = self.config.kv_heads() * self.config.head();
        let mut cursor = 0;
        for part in snapshot.parts(slot, self.config.layers(), self.cache_rows, row) {
            let from = cursor..cursor + part.len();
            cursor = from.end;
            gpu.write::<f32>(&mut self.keys, proof)[part.start..part.end].copy_from_slice(&snapshot.keys()[from.start..from.end]);
            gpu.write::<f32>(&mut self.values, proof)[part].copy_from_slice(&snapshot.values()[from]);
        }
        self.filled[slot] = snapshot.filled();
    }
}
