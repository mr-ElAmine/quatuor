use crate::domain::kernel::kernel_abi_types::D_BLOCK;

/// The draft's head keeps the tokens below this id, and the control and user-defined tokens (V1's `--draft-vocab`).
pub const DRAFT_VOCAB: usize = 65_536;

/// Maximum number of input rows in one target cycle or draft ingest.
pub const MAX_ROWS: usize = 1024;

/// Rows of a cycle that verifies a draft or gets the head on every row: such a cycle keeps
/// each GDN layer's rows for the replay, and the logits of all its rows.
pub const VERIFY_ROWS: usize = 128;

/// From this many rows on, the expert kernels group the rows by expert. Verify GPU time
/// against 16, measured with the tiles of `STAGE_ROWS_EXPERTS` from as many rows: -2.6 % at 4
/// streams (about 18 rows a cycle, some under 16), -1 % at 2, the same at 1.
pub const GROUPED_ROWS: usize = 8;

/// Rows from which the half-precision experts of the iq formats (`ColumnFormat::expert_half`) run on
/// tiles of `TILE_PAIRS` pairs of one expert (`expert_stage_*`), each weight decoded once per
/// tile, and the tiles of a few pairs pair by pair (`expert_thin_*`). Before `expert_thin`,
/// cycle time against the grouped kernels, measured: +4 % at 20 rows, -2 % at 24, -5 % at 32,
/// -19 % at 64, -21 % at 96; with it, the tiles pay from `GROUPED_ROWS` on.
pub const STAGE_ROWS_EXPERTS: usize = GROUPED_ROWS;

/// Rows from which the grouped expert kernels take the pairs of one expert 8 at a time, not 4
/// (the `_b8` variants): enough pairs per expert to pay for their extra registers and
/// threadgroup memory. Measured expert time of the 8 variant against the 4 one: +7 % at 32
/// rows, +1 % at 64, -1.6 % at 96, -3.7 % at 131, -5 % at 256.
pub const WIDE_ROWS: usize = 96;

/// Threads of `gdn_step`: one SIMD group per 8 state columns of a 128-column head.
pub const GDN_THREADS: usize = 512;

/// The positions a row attends split into at most `ATT_CHUNKS` chunks, in whole steps of 32.
pub const ATT_STEP: usize = 32;

/// The SIMD groups `qsa_attend` aims at, one per chunk of a row and a key head: a cycle of
/// many rows splits their positions in fewer chunks (measured best at 1024 rows: 2 chunks).
pub const ATT_SIMD_GROUPS: usize = 4096;

/// The layers before which a cycle's command buffer is sent: the GPU starts on the first layers while the next ones
/// are encoded (+12 to +19 % tokens per second at 1 stream).
pub const SEND_BEFORE_LAYERS: [usize; 4] = [1, 4, 10, 20];

/// From this many slots, a commit goes to the GPU's side queue, which runs it alongside the
/// draft. Against the main queue, with the GDN states in half: +4.4 % tokens per second at
/// 8 streams and +2.7 % at 16, the same at 4; at 1, the wait on the other queue costs up to
/// 1.5 ms per cycle.
pub const SIDE_COMMIT_SLOTS: usize = 8;

/// Each profile sample uses 16 bytes out of the 32 KiB of a Metal counter buffer.
pub const PROFILED_DISPATCHES: usize = 2048;
pub const MAX_BLOCKS: usize = VERIFY_ROWS / D_BLOCK;
