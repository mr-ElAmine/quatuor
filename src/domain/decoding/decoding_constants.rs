/// Rows of one cycle: the column kernels take at most 8.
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

/// Threads of `gdn_step`: one SIMD group per 8 state columns of a 128-column head.
pub const GDN_THREADS: usize = 512;
