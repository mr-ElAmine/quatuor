use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::kernel::kernel_abi_types::Row;

/// The recurrent states and KV caches of every slot.
pub struct TargetState<A: GpuInfrastructureInterface> {
    /// `[slot][GDN layer][3][conv channels]`
    pub(crate) conv: A::Buffer,
    /// `[slot][GDN layer][value head][column][row]`
    pub(crate) ssm: A::Buffer,
    /// `[slot][QSA layer][position][kv heads × head]`, half precision.
    pub(crate) keys: A::Buffer,
    pub(crate) values: A::Buffer,
    /// `[slot][QSA layer][position][128]`, bf16: the indexer's raw keys.
    pub(crate) index_keys: A::Buffer,
    /// `[slot][QSA layer][block][128]`, bf16: the indexer's key of each complete block.
    pub(crate) index_blocks: A::Buffer,
    /// `[slot][9][streams × embd]`
    pub(crate) ple: A::Buffer,
}

/// The activations of a cycle, sized for `MAX_ROWS` rows (the logits for `VERIFY_ROWS`).
pub struct TargetActivations<A: GpuInfrastructureInterface> {
    pub(crate) res: A::Buffer,
    pub(crate) xn: A::Buffer,
    pub(crate) lo: A::Buffer,
    pub(crate) act: A::Buffer,
    pub(crate) gate: A::Buffer,
    pub(crate) mixed: A::Buffer,
    /// `mixed` in half precision, the input of the half-precision expert kernels.
    pub(crate) mixed_h: A::Buffer,
    pub(crate) out: A::Buffer,
    /// `qkvz`, `ba` and `co` keep each GDN layer's rows (`VERIFY_ROWS` per layer) in a
    /// verify cycle, from which a commit replays the accepted rows; the other cycles share
    /// one place for all layers.
    pub(crate) qkvz: A::Buffer,
    pub(crate) ba: A::Buffer,
    pub(crate) co: A::Buffer,
    /// Per row of a cycle, from `gdn_prep`: (beta, decay) of each value head, and k.q of each
    /// key head.
    pub(crate) gdn_gd: A::Buffer,
    pub(crate) gdn_qk: A::Buffer,
    pub(crate) gdn_y: A::Buffer,
    /// The normalized PLE rows of the cycle.
    pub(crate) ple_stash: A::Buffer,
    /// `[row][capture][embd]`: the block inputs the draft reads.
    pub(crate) captures: A::Buffer,
    pub(crate) qg: A::Buffer,
    pub(crate) kx: A::Buffer,
    pub(crate) vx: A::Buffer,
    pub(crate) queries: A::Buffer,
    pub(crate) attn: A::Buffer,
    /// `[row][head][chunk][head dims]` and `[row][head][chunk]` (max, sum): the attention of
    /// each chunk of the positions a row attends, before `qsa_combine`.
    pub(crate) attn_part: A::Buffer,
    pub(crate) attn_ml: A::Buffer,
    /// The indexer's projections, then its queries (bf16), the scores of each row's complete
    /// blocks and the list of the blocks it attends.
    pub(crate) index_qraw: A::Buffer,
    pub(crate) index_kraw: A::Buffer,
    pub(crate) index_q: A::Buffer,
    pub(crate) index_scores: A::Buffer,
    pub(crate) index_lists: A::Buffer,
    pub(crate) router: A::Buffer,
    pub(crate) route: A::Buffer,
    /// The rows that get the head, and their final mixed rows side by side.
    pub(crate) head_rows: A::Buffer,
    pub(crate) head_in: A::Buffer,
    pub(crate) shared_gate: A::Buffer,
    pub(crate) experts: A::Buffer,
    /// `experts` in half precision, for the half-precision expert kernels.
    pub(crate) experts_h: A::Buffer,
    pub(crate) moe: A::Buffer,
    pub(crate) shared_h: A::Buffer,
    pub(crate) shared_u: A::Buffer,
    /// The plan of the grouped expert kernels (`kernels/model.metal`, `moe_count`).
    pub(crate) plan: A::Buffer,
    /// The steps of the plan: the pairs of each expert in each slice of the route, where they
    /// start in the plan, and the rank of each pair in its slice.
    pub(crate) group_counts: A::Buffer,
    pub(crate) group_base: A::Buffer,
    pub(crate) group_ranks: A::Buffer,
    /// The tiles of `expert_stage_*`: their count, then each as its expert's place in the plan
    /// and its rank among the expert's tiles.
    pub(crate) group_tiles: A::Buffer,
    /// `[row][used][embd]`: each expert's weighted output, before their sum.
    pub(crate) parts: A::Buffer,
    pub(crate) shared: A::Buffer,
    pub(crate) emb: A::Buffer,
    pub(crate) ple_key: A::Buffer,
    pub(crate) ple_value: A::Buffer,
    pub(crate) logits: A::Buffer,
    pub(crate) tokens: A::Buffer,
    pub(crate) rows: A::Buffer,
    pub(crate) groups: A::Buffer,
    pub(crate) taps: A::Buffer,
    pub(crate) none: A::Buffer,
}

/// The host buffers of a cycle and of a prefetch, reserved at load and refilled in place: nothing in a cycle allocates.
pub struct TargetScratch {
    /// The length of each slot's history before the cycle.
    pub(super) lengths: Vec<usize>,
    /// The groups of the cycle's rows, one per slot; then those of the commit.
    pub(super) groups: Vec<Group>,
    /// The slot and the position of each row.
    pub(super) infos: Vec<Row>,
    /// The last row of each group, which gets the head.
    pub(super) last: Vec<u32>,
    /// The greedy tokens that the cycle returns.
    pub(super) tokens: Vec<u32>,
    /// The embedding row of one token.
    pub(super) row: Vec<f32>,
    /// The PLE table rows of each row of a cycle, `config.ple().heads()` per row.
    pub(super) ple_rows: Vec<usize>,
    /// The PLE table rows of one position that `prefetch` asks for.
    pub(super) table_rows: Vec<usize>,
}
