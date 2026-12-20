use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

#[derive(Clone, Copy)]
pub struct DraftMatrix {
    pub(super) handle: WeightMatrix,
    pub(super) part: &'static str,
}

/// Vector fields are byte offsets in the shared vectors arena.
pub struct DraftLayerWeights {
    pub(super) attention: DraftMatrix,
    pub(super) q: DraftMatrix,
    pub(super) k: DraftMatrix,
    pub(super) v: DraftMatrix,
    pub(super) o: DraftMatrix,
    pub(super) mlp: DraftMatrix,
    pub(super) gate: DraftMatrix,
    pub(super) up: DraftMatrix,
    pub(super) down: DraftMatrix,
    pub(super) input_norm: usize,
    pub(super) post_norm: usize,
    pub(super) attention_base: usize,
    pub(super) mlp_base: usize,
    pub(super) q_norm: usize,
    pub(super) k_norm: usize,
}

pub struct DraftWeights<A: GpuInfrastructureInterface> {
    pub(super) codes: A::Buffer,
    pub(super) scales: A::Buffer,
    pub(super) vectors: A::Buffer,
    pub(super) layers: Vec<DraftLayerWeights>,
    pub(super) fc: DraftMatrix,
    pub(super) head: DraftMatrix,
    pub(super) selector: DraftMatrix,
    pub(super) hidden_norm: usize,
    pub(super) norm: usize,
}

impl<A: GpuInfrastructureInterface> DraftWeights<A> {
    pub(super) fn vector(&self, offset: usize) -> Bind<'_, A::Buffer> {
        Bind::new(&self.vectors, offset)
    }

    pub(super) fn matrix(&self, weight: DraftMatrix) -> LinearMatrix<'_, A::Buffer> {
        LinearMatrix::new(weight.handle, &self.codes, &self.scales, weight.part)
    }

    pub(super) fn bytes(&self, gpu: &GpuService<A>) -> usize {
        [&self.codes, &self.scales, &self.vectors].into_iter().map(|arena| gpu.buffer_length(arena)).sum()
    }
}
