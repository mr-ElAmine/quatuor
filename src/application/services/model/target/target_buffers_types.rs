use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::kernel::kernel_abi_types::Row;

/// The recurrent states and KV caches of every slot.
pub struct TargetState<A: GpuInfrastructureInterface> {
    /// `[slot][GDN layer][3][conv channels]`
    pub(super) conv: A::Buffer,
    /// `[slot][GDN layer][value head][column][row]`
    pub(super) ssm: A::Buffer,
    /// `[slot][QSA layer][position][kv heads × head]`, half precision.
    pub(super) keys: A::Buffer,
    pub(super) values: A::Buffer,
    /// `[slot][QSA layer][position][128]`, bf16: the indexer's raw keys.
    pub(super) index_keys: A::Buffer,
    /// `[slot][QSA layer][block][128]`, bf16: the indexer's key of each complete block.
    pub(super) index_blocks: A::Buffer,
    /// `[slot][9][streams × embd]`
    pub(super) ple: A::Buffer,
}

/// The activations of a cycle, sized for `MAX_ROWS` rows (the logits for `VERIFY_ROWS`).
pub struct TargetActivations<A: GpuInfrastructureInterface> {
    pub(super) res: A::Buffer,
    pub(super) xn: A::Buffer,
    pub(super) lo: A::Buffer,
    pub(super) act: A::Buffer,
    pub(super) gate: A::Buffer,
    pub(super) mixed: A::Buffer,
    /// `mixed` in half precision, the input of the half-precision expert kernels.
    pub(super) mixed_h: A::Buffer,
    pub(super) out: A::Buffer,
    /// `qkvz`, `ba` and `co` keep each GDN layer's rows (`VERIFY_ROWS` per layer) in a
    /// verify cycle, from which a commit replays the accepted rows; the other cycles share
    /// one place for all layers.
    pub(super) qkvz: A::Buffer,
    pub(super) ba: A::Buffer,
    pub(super) co: A::Buffer,
    /// Per row of a cycle, from `gdn_prep`: (beta, decay) of each value head, and k.q of each
    /// key head.
    pub(super) gdn_gd: A::Buffer,
    pub(super) gdn_qk: A::Buffer,
    pub(super) gdn_y: A::Buffer,
    /// The normalized PLE rows of the cycle.
    pub(super) ple_stash: A::Buffer,
    /// `[row][capture][embd]`: the block inputs the draft reads.
    pub(super) captures: A::Buffer,
    pub(super) qg: A::Buffer,
    pub(super) kx: A::Buffer,
    pub(super) vx: A::Buffer,
    pub(super) queries: A::Buffer,
    pub(super) attn: A::Buffer,
    /// `[row][head][chunk][head dims]` and `[row][head][chunk]` (max, sum): the attention of
    /// each chunk of the positions a row attends, before `qsa_combine`.
    pub(super) attn_part: A::Buffer,
    pub(super) attn_ml: A::Buffer,
    /// The indexer's projections, then its queries (bf16), the scores of each row's complete
    /// blocks and the list of the blocks it attends.
    pub(super) index_qraw: A::Buffer,
    pub(super) index_kraw: A::Buffer,
    pub(super) index_q: A::Buffer,
    pub(super) index_scores: A::Buffer,
    pub(super) index_lists: A::Buffer,
    pub(super) router: A::Buffer,
    pub(super) route: A::Buffer,
    /// The rows that get the head, and their final mixed rows side by side.
    pub(super) head_rows: A::Buffer,
    pub(super) head_in: A::Buffer,
    pub(super) shared_gate: A::Buffer,
    pub(super) experts: A::Buffer,
    /// `experts` in half precision, for the half-precision expert kernels.
    pub(super) experts_h: A::Buffer,
    pub(super) moe: A::Buffer,
    pub(super) shared_h: A::Buffer,
    pub(super) shared_u: A::Buffer,
    /// The plan of the grouped expert kernels (`kernels/model.metal`, `moe_count`).
    pub(super) plan: A::Buffer,
    /// The steps of the plan: the pairs of each expert in each slice of the route, where they
    /// start in the plan, and the rank of each pair in its slice.
    pub(super) group_counts: A::Buffer,
    pub(super) group_base: A::Buffer,
    pub(super) group_ranks: A::Buffer,
    /// The tiles of `expert_stage_*`: their count, then each as its expert's place in the plan
    /// and its rank among the expert's tiles.
    pub(super) group_tiles: A::Buffer,
    /// `[row][used][embd]`: each expert's weighted output, before their sum.
    pub(super) parts: A::Buffer,
    pub(super) shared: A::Buffer,
    pub(super) emb: A::Buffer,
    pub(super) ple_key: A::Buffer,
    pub(super) ple_value: A::Buffer,
    pub(super) logits: A::Buffer,
    pub(super) tokens: A::Buffer,
    pub(super) rows: A::Buffer,
    pub(super) groups: A::Buffer,
    pub(super) taps: A::Buffer,
    pub(super) none: A::Buffer,
}

/// The host buffers of a cycle and of a prefetch, reserved at load and refilled in place: nothing in a cycle allocates.
pub struct TargetScratch {
    pub(super) ple_cache: PleRowCache,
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

/// A set has a small ring of full tags. Only successful misses advance the ring.
#[derive(Clone, Default)]
pub struct PleSet {
    tags: [Option<usize>; Self::WAYS],
    next: usize,
}

impl PleSet {
    pub(super) const WAYS: usize = 8;
}

/// A bounded cache of the exact f32 rows returned by the model file.
/// A tag belongs to this model and becomes valid only after the whole read succeeds.
pub struct PleRowCache {
    sets: Vec<PleSet>,
    values: Vec<f32>,
    missing: Vec<usize>,
    width: usize,
}

impl PleRowCache {
    pub(super) fn new(sets: Vec<PleSet>, values: Vec<f32>, missing: Vec<usize>, width: usize) -> Self {
        Self { sets, values, missing, width }
    }

    pub(super) fn missing(&mut self, rows: &[usize]) -> &[usize] {
        self.missing.clear();
        self.missing.extend(rows.iter().copied().filter(|&r| !self.sets[r % self.sets.len()].tags.contains(&Some(r))));
        &self.missing
    }

    pub(super) fn read(&mut self, rows: &[usize], out: &mut [f32], mut load: impl FnMut(&[usize], &mut [f32]) -> Result<(), AppError>) -> Result<(), AppError> {
        for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(self.width)) {
            let group = row % self.sets.len();
            let set = &mut self.sets[group];
            let start = group * PleSet::WAYS;
            if let Some(hit) = set.tags.iter().position(|&tag| tag == Some(row)) {
                dst.copy_from_slice(&self.values[(start + hit) * self.width..][..self.width]);
            } else {
                load(&[row], dst)?;
                self.values[(start + set.next) * self.width..][..self.width].copy_from_slice(dst);
                set.tags[set.next] = Some(row);
                set.next = (set.next + 1) % PleSet::WAYS;
            }
        }
        Ok(())
    }
}
