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
    pub(crate) attention: DraftMatrix,
    pub(crate) q: DraftMatrix,
    pub(crate) k: DraftMatrix,
    pub(crate) v: DraftMatrix,
    pub(crate) o: DraftMatrix,
    pub(crate) mlp: DraftMatrix,
    pub(crate) gate: DraftMatrix,
    pub(crate) up: DraftMatrix,
    pub(crate) down: DraftMatrix,
    pub(crate) input_norm: usize,
    pub(crate) post_norm: usize,
    pub(crate) attention_base: usize,
    pub(crate) mlp_base: usize,
    pub(crate) q_norm: usize,
    pub(crate) k_norm: usize,
}
pub struct DraftWeights<A: GpuInfrastructureInterface> {
    pub(super) codes: A::Buffer,
    pub(super) scales: A::Buffer,
    pub(super) vectors: A::Buffer,
    pub(crate) layers: Vec<DraftLayerWeights>,
    pub(crate) fc: DraftMatrix,
    pub(crate) head: DraftMatrix,
    pub(crate) selector: DraftMatrix,
    pub(crate) hidden_norm: usize,
    pub(crate) norm: usize,
}
impl<A: GpuInfrastructureInterface> DraftWeights<A> {
    pub(crate) fn vector(&self, offset: usize) -> Bind<'_, A::Buffer> {
        Bind::new(&self.vectors, offset)
    }
    pub(crate) fn matrix(&self, weight: DraftMatrix) -> LinearMatrix<'_, A::Buffer> {
        LinearMatrix::new(weight.handle, &self.codes, &self.scales, weight.part)
    }
    pub(crate) fn bytes(&self, gpu: &GpuService<A>) -> usize {
        [&self.codes, &self.scales, &self.vectors].into_iter().map(|arena| gpu.buffer_length(arena)).sum()
    }
}
