use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuPending;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::linear::linear_service::LinearService;
use crate::application::services::model::target::target_buffers_types::TargetActivations;
use crate::application::services::model::target::target_buffers_types::TargetScratch;
use crate::application::services::model::target::target_buffers_types::TargetState;
use crate::application::services::model::target::target_weights_types::TargetWeights;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::model::model_types::ModelConfig;

/// The target on the GPU, built by `TargetLoaderService`: what its blocks read and the state of its cycles, for `slots`
/// streams of `context` positions each. Its fields are `pub(super)`: its blocks share them.
pub struct TargetModelService<'a, A: GpuInfrastructureInterface> {
    /// The embedding and PLE rows of each token, and their prefetch.
    pub(super) target_file: &'a dyn TargetFileServiceInterface,
    pub(super) config: ModelConfig,
    pub(super) weights: TargetWeights<A>,
    pub(super) slots: usize,
    pub(super) context: usize,
    /// The context passes the indexer's `top_k` tokens: QSA runs the indexer.
    pub(super) indexer: bool,
    /// The index of each layer among the layers of its kind.
    pub(super) kind_index: Vec<usize>,
    /// For each GDN layer: the offsets, in floats, of its `ssm_dt.bias` and `ssm_a` among
    /// the vectors on the GPU.
    pub(super) gdn_vectors: A::Buffer,
    pub(super) gdn_layers: usize,
    pub(super) qsa_layers: usize,
    pub(super) state: TargetState<A>,
    pub(super) a: TargetActivations<A>,
    pub(super) rope: A::Buffer,
    /// Layers after which the mean of the streams is kept.
    pub(super) taps: Vec<usize>,
    /// Layers whose next layer's block input is kept for the draft.
    pub(super) captures: Vec<usize>,
    /// The expert kernels take their inputs in half precision and multiply in it.
    pub(super) half_experts: bool,
    /// The products with the weight matrices, and their linear mode (`half_dense`).
    pub(super) linear: LinearService,
    /// Rows from which the half expert kernels of the iq formats run on matrix
    /// tiles: `STAGE_ROWS_EXPERTS`, changed only to compare them on other cycles.
    pub(super) tile_rows: usize,
    /// The tokens of each slot's stream so far, each reserved to `context` at load.
    pub(super) history: Vec<Vec<u32>>,
    /// The proof of the last wait: the host reads and writes the buffers under it between cycles.
    pub(super) settled: GpuSettled,
    /// The last commit, which the GPU may still run alongside the draft: `settle` waits for it before the CPU touches
    /// the state or the cycle buffers again.
    pub(super) committing: Option<GpuPending<A>>,
    /// The groups of the last cycle that verified a draft, and the length of each slot's history before it; reserved to
    /// `slots` at load.
    pub(super) verified: Vec<(Group, usize)>,
    /// `verified` holds the groups of the last cycle, which verified a draft that no commit has kept yet.
    pub(super) uncommitted: bool,
    pub(super) scratch: TargetScratch,
}

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// The bytes of the target's weight arenas on the GPU.
    pub(crate) fn weight_bytes(&self, gpu: &GpuService<A>) -> usize {
        self.weights.bytes(gpu)
    }

    /// Runs the expert kernels in half precision (inputs and products, sums in float): faster, with relative errors
    /// near 1e-3 on the expert outputs. Off by default: exact.
    pub(crate) fn set_half_experts(&mut self, on: bool) {
        self.half_experts = on;
    }

    pub(crate) fn half_experts(&self) -> bool {
        self.half_experts
    }

    /// Runs the half expert kernels on matrix tiles from `rows` rows per cycle.
    pub(crate) fn set_tile_rows(&mut self, rows: usize) {
        self.tile_rows = rows;
    }

    /// Decodes the weights of the dense matrix-tile kernels in half where a kernel exists (scales rounded to half:
    /// relative errors near 1e-3 on the outputs). Off by default.
    pub(crate) fn set_half_dense(&mut self, on: bool) {
        self.linear.set_half_dense(on);
    }

    pub(crate) fn half_dense(&self) -> bool {
        self.linear.half_dense()
    }
}

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    pub(crate) fn embedding(&self, token: u32, out: &mut [f32]) -> Result<(), AppError> {
        self.target_file.embedding_row(token, out)
    }
}
