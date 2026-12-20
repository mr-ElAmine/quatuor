use crate::application::services::infrastructure::gpu::gpu_service_types::GpuPending;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::linear::linear_service::LinearService;
use crate::application::services::model::target::target_buffers_types::TargetActivations;
use crate::application::services::model::target::target_buffers_types::TargetScratch;
use crate::application::services::model::target::target_buffers_types::TargetState;
use crate::application::services::model::target::target_weights_types::TargetWeights;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::model::model_types::ModelConfig;

/// The target on the GPU, built by `TargetLoaderService`: what its blocks read and the state of its cycles, for `slots`
/// streams of `context` positions each. The fields that `src/legacy/` still reads are `pub(crate)`.
pub struct TargetModelService<'a, A: GpuInfrastructureInterface> {
    /// The embedding and PLE rows of each token, and their prefetch.
    pub(crate) target_file: &'a dyn TargetFileServiceInterface,
    pub(crate) config: ModelConfig,
    pub(crate) weights: TargetWeights<A>,
    pub(crate) slots: usize,
    pub(crate) context: usize,
    /// The context passes the indexer's `top_k` tokens: QSA runs the indexer.
    pub(crate) indexer: bool,
    /// The index of each layer among the layers of its kind.
    pub(crate) kind_index: Vec<usize>,
    /// For each GDN layer: the offsets, in floats, of its `ssm_dt.bias` and `ssm_a` among
    /// the vectors on the GPU.
    pub(crate) gdn_vectors: A::Buffer,
    pub(crate) gdn_layers: usize,
    pub(crate) qsa_layers: usize,
    pub(crate) state: TargetState<A>,
    pub(crate) a: TargetActivations<A>,
    pub(crate) rope: A::Buffer,
    /// Layers after which the mean of the streams is kept.
    pub(crate) taps: Vec<usize>,
    /// Layers whose next layer's block input is kept for the draft.
    pub(crate) captures: Vec<usize>,
    /// The expert kernels take their inputs in half precision and multiply in it.
    pub(crate) half_experts: bool,
    /// The products with the weight matrices, and their linear mode (`half_dense`).
    pub(crate) linear: LinearService,
    /// Rows from which the half expert kernels of the iq formats run on matrix
    /// tiles: `STAGE_ROWS_EXPERTS`, changed only to compare them on other cycles.
    pub(crate) tile_rows: usize,
    /// The tokens of each slot's stream so far, each reserved to `context` at load.
    pub(crate) history: Vec<Vec<u32>>,
    /// The proof of the last wait: the host reads and writes the buffers under it between cycles.
    pub(crate) settled: GpuSettled,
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
