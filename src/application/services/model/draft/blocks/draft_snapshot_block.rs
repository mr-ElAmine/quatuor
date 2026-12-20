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

    /// The positions of `slot`'s stream, and with `kv` their keys and values: what `restore`
    /// needs to resume the stream there (`Engine::snapshot`).
    pub fn snapshot(&self, gpu: &GpuService<A>, proof: &GpuSettled, slot: usize, kv: bool) -> DraftSnapshot {
        let filled = self.filled[slot];
        let mut snapshot = DraftSnapshot::new(filled);
        if kv {
            let row = self.config.kv_heads() * self.config.head();
            for layer in 0..self.config.layers() {
                let at = (slot * self.config.layers() + layer) * self.context * row;
                snapshot.append_layer(&gpu.read::<f32>(&self.keys, proof)[at..at + filled * row], &gpu.read::<f32>(&self.values, proof)[at..at + filled * row]);
            }
        }
        snapshot
    }

    /// Resumes in `slot` the stream that `snapshot` closes (`Engine::restore`).
    pub fn restore(&mut self, gpu: &GpuService<A>, proof: &GpuSettled, slot: usize, snapshot: &DraftSnapshot) {
        if !snapshot.keys().is_empty() {
            let row = self.config.kv_heads() * self.config.head();
            let len = snapshot.filled() * row;
            for layer in 0..self.config.layers() {
                let at = (slot * self.config.layers() + layer) * self.context * row;
                let from = layer * len..(layer + 1) * len;
                gpu.write::<f32>(&mut self.keys, proof)[at..at + len].copy_from_slice(&snapshot.keys()[from.start..from.end]);
                gpu.write::<f32>(&mut self.values, proof)[at..at + len].copy_from_slice(&snapshot.values()[from]);
            }
        }
        self.filled[slot] = snapshot.filled();
    }
}
