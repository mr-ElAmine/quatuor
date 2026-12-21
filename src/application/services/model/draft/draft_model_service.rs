use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::draft::draft_weights_types::DraftWeights;
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::DraftRow;
use crate::domain::model::model_types::DraftConfig;

pub struct DraftModelService<'a, A: GpuInfrastructureInterface> {
    pub(super) scratch: DraftScratch,
    pub(super) config: DraftConfig,
    pub(super) weights: DraftWeights<A>,
    /// The tokens of the draft's vocabulary head, in the order of its rows.
    pub(super) head_ids: Vec<u32>,
    /// The predecessor codebook of `file`, looked up once.
    pub(super) predecessor_codebook: &'a [u8],
    pub(super) context: usize,
    /// Physical positions per slot and layer. `RoPE` and stream lengths stay absolute.
    pub(super) cache_rows: usize,
    /// Positions of each slot's stream in the draft's KV cache.
    pub(super) filled: Vec<usize>,
    pub(super) mask_row: Vec<f32>,
    /// `[slot][layer][position % cache_rows][256]`
    pub(super) keys: A::Buffer,
    pub(super) values: A::Buffer,
    pub(super) rope: A::Buffer,
    pub(super) h: A::Buffer,
    pub(super) hn: A::Buffer,
    pub(super) dynamic: A::Buffer,
    pub(super) xa: A::Buffer,
    pub(super) q: A::Buffer,
    pub(super) kb: A::Buffer,
    pub(super) vb: A::Buffer,
    pub(super) att: A::Buffer,
    pub(super) ao: A::Buffer,
    pub(super) gate: A::Buffer,
    pub(super) up: A::Buffer,
    pub(super) logits: A::Buffer,
    pub(super) top_index: A::Buffer,
    pub(super) top_value: A::Buffer,
    pub(super) log_sum: A::Buffer,
    pub(super) select: A::Buffer,
    /// The selector's codebooks (bf16) for the head's tokens, in the order of its rows.
    pub(super) predecessor: A::Buffer,
    pub(super) successor: A::Buffer,
    /// Per block, the predecessor row (bf16) of its anchor, which may lie outside the head.
    pub(super) anchor_rows: A::Buffer,
    /// Per block, the head rows of the chosen path and their probabilities.
    pub(super) chosen: A::Buffer,
    pub(super) chosen_probability: A::Buffer,
    pub(super) rows: A::Buffer,
    pub(super) ctx: A::Buffer,
    pub(super) ctx_n: A::Buffer,
    pub(super) kx: A::Buffer,
    pub(super) vx: A::Buffer,
    pub(super) ctx_rows: A::Buffer,
}

pub(super) struct DraftScratch {
    pub(super) rows: Vec<DraftRow>,
    pub(super) proposals: Vec<Proposal>,
}

impl<A: GpuInfrastructureInterface> DraftModelService<'_, A> {
    pub(crate) fn weight_bytes(&self, gpu: &GpuService<A>) -> usize {
        self.weights.bytes(gpu)
    }
}
