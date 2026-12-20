use crate::application::services::model::draft::draft_weights_types::DraftWeights;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::model::model_types::DraftConfig;
pub struct DraftModelService<'a, A: GpuInfrastructureInterface> {
    pub(crate) config: DraftConfig,
    pub(crate) weights: DraftWeights<A>,
    /// The tokens of the draft's vocabulary head, in the order of its rows.
    pub(crate) head_ids: Vec<u32>,
    /// The predecessor codebook of `file`, looked up once.
    pub(crate) predecessor_codebook: &'a [u8],
    pub(crate) context: usize,
    /// Positions of each slot's stream in the draft's KV cache.
    pub(crate) filled: Vec<usize>,
    pub(crate) mask_row: Vec<f32>,
    /// `[slot][layer][position][256]`
    pub(crate) keys: A::Buffer,
    pub(crate) values: A::Buffer,
    pub(crate) rope: A::Buffer,
    pub(crate) h: A::Buffer,
    pub(crate) hn: A::Buffer,
    pub(crate) dynamic: A::Buffer,
    pub(crate) xa: A::Buffer,
    pub(crate) q: A::Buffer,
    pub(crate) kb: A::Buffer,
    pub(crate) vb: A::Buffer,
    pub(crate) att: A::Buffer,
    pub(crate) ao: A::Buffer,
    pub(crate) gate: A::Buffer,
    pub(crate) up: A::Buffer,
    pub(crate) logits: A::Buffer,
    pub(crate) top_index: A::Buffer,
    pub(crate) top_value: A::Buffer,
    pub(crate) log_sum: A::Buffer,
    pub(crate) select: A::Buffer,
    /// The selector's codebooks (bf16) for the head's tokens, in the order of its rows.
    pub(crate) predecessor: A::Buffer,
    pub(crate) successor: A::Buffer,
    /// Per block, the predecessor row (bf16) of its anchor, which may lie outside the head.
    pub(crate) anchor_rows: A::Buffer,
    /// Per block, the head rows of the chosen path and their probabilities.
    pub(crate) chosen: A::Buffer,
    pub(crate) chosen_probability: A::Buffer,
    pub(crate) rows: A::Buffer,
    pub(crate) ctx: A::Buffer,
    pub(crate) ctx_n: A::Buffer,
    pub(crate) kx: A::Buffer,
    pub(crate) vx: A::Buffer,
    pub(crate) ctx_rows: A::Buffer,
}
