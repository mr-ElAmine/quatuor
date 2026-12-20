// The host–kernel ABI, in one place: `abi_macro.rs` expands it into the application's Rust items, and the builder, which
// `include!`s this file, into the kernels' `abi.h` (`builder/abi_header.rs`). A copy left in a kernel source no longer
// compiles: Metal refuses the redefinition. The values and layouts are V1's (`kernels/production/model.metal`,
// `draft.metal`, `column.metal` and `kernels/include/common.h`).

use crate::domain::kernel::abi_macro::abi;

abi! {
    constants {
        // The target model (kernels/production/model.metal).
        kernel const EMBD = 2048;
        kernel const STREAMS = 4;
        /// The streams of one row, side by side.
        kernel const WIDTH = EMBD * STREAMS;

        /// Gated DeltaNet head.
        kernel const HEAD = 128;
        kernel const KEY_HEADS = 16;
        kernel const VALUE_HEADS = 32;
        /// q, k and v channels.
        kernel const CONV = 8192;
        /// q, k, v, then z.
        kernel const QKVZ = 12288;
        kernel const GDN_OUT = 4096;

        /// QSA.
        kernel const Q_HEADS = 16;
        kernel const KV_HEADS = 2;
        kernel const Q_HEAD = 256;
        kernel const KV_WIDTH = KV_HEADS * Q_HEAD;

        /// The QSA indexer: past `IDX_TOP` complete blocks of `IDX_BLOCK` tokens, a row attends to the `IDX_TOP` blocks it
        /// scores highest and to its tail (the tokens after its last complete block).
        shared const IDX_HEADS = 4;
        shared const IDX_DIM = 128;
        shared const IDX_BLOCK = 4;
        shared const IDX_TOP = 512;

        kernel const EXPERTS = 256;
        kernel const USED = 8;

        /// (kernel - 1) * dilation rows of history.
        kernel const PLE_TAPS = 9;

        /// State columns per SIMD group.
        kernel const GDN_COLUMNS = 8;
        /// The chunks a row's positions split into at most: the size of the partial results that `qsa_combine` merges.
        shared const ATT_CHUNKS = 9;
        /// The pairs of the route that one threadgroup of `moe_count` and `moe_place` takes: a slice.
        shared const GROUP_SLICE = 256;

        // The DFlash2 draft (kernels/production/draft.metal).
        shared const D_EMBD = 2048;
        shared const D_HEAD = 128;
        /// 2 key-value heads of 128.
        shared const D_KV = 256;
        /// Query heads per key-value head.
        shared const D_Q_PER_KV = 8;
        /// Rows of a draft block: the anchor, then the positions it proposes.
        shared const D_BLOCK = 8;
        /// Convolution groups of 16 channels.
        shared const D_GROUPS = 128;
        shared const D_TAPS = 2;
        /// Candidates kept per position.
        shared const D_TOP = 16;

        /// The plan of a grouped expert product (`model.metal`, `moe_count` to `moe_place`): [0] the active experts, then for
        /// each its expert, the first entry of its pairs in the list and their count, then that list of pair indices
        /// (pair t * used + k is the k-th expert of row t).
        kernel const PLAN_EXPERTS = 1;
        kernel const PLAN_START = 257;
        kernel const PLAN_COUNT = 513;
        shared const PLAN_PAIRS = 769;

        /// The pairs of one tile of `expert_stage` (`column.metal`), listed by `moe_scan`.
        shared const TILE_PAIRS = 32;
        /// The tiles of `THIN_PAIRS` pairs or fewer, which `expert_thin` multiplies pair by pair (measured: 2, 4 and 8
        /// within 2 % of each other on verify cycles).
        kernel const THIN_PAIRS = 4;

        /// Halves per column of `column_stage`'s stage: the 8 columns of a matrix tile fall in distinct banks.
        kernel const STAGE_STRIDE = 40;
    }

    structs {
        /// A row of a target cycle: the state slot of its stream and its position.
        struct Row {
            slot: u32,
            pos: u32,
        }

        /// The consecutive rows of one stream in a target cycle.
        struct Group {
            slot: u32,
            first: u32,
            count: u32,
            unused: u32,
        }

        /// Parameters of the model kernels (kernels/production/model.metal).
        struct Step {
            /// The row length a kernel reads, see each kernel.
            width: u32,
            /// HC: the low rank; the inject weights follow it.
            rank: u32,
            /// The layer's index among the layers of its kind.
            layer: u32,
            /// Layers of that kind.
            layers: u32,
            /// Positions per stream in the KV cache.
            context: u32,
            eps: f32,
            scale: f32,
            /// 1: the cycle verifies a draft, the recurrent states stay as they are.
            verify: u32,
        }

        /// Parameters of the draft kernels (kernels/production/draft.metal).
        struct DraftStep {
            /// Draft layer.
            layer: u32,
            /// Draft layers.
            layers: u32,
            /// Positions per slot in the KV cache.
            context: u32,
            /// Convolution: 0 before the block, 1 after it.
            side: u32,
            /// Convolution: add to y.
            accumulate: u32,
            /// `head_norm_rope`: heads per row.
            heads: u32,
            /// `head_norm_rope`: floats per row; `top_k`: logits per row.
            stride: u32,
            /// Attention: a query sees the keys less than `window` positions back.
            window: u32,
            eps: f32,
            scale: f32,
            unused0: u32,
            unused1: u32,
        }

        /// A row of the draft: its stream's slot, its position, and (block rows) the first row of its block, whose
        /// position is the anchor's: the context ends before it.
        struct DraftRow {
            slot: u32,
            pos: u32,
            first: u32,
            unused: u32,
        }

        /// Laboratory read stream and arithmetic peak.
        struct LabStreamParams {
            vectors_per_thread: u32,
        }
        struct LabFmaParams {
            iterations: u32,
        }
        /// Shape of a linear map applied to a batch of activation rows.
        struct LinearParams {
            in_dim: u32,
            out_dim: u32,
            rows: u32,
            in_stride: u32,
            out_stride: u32,
        }

        /// Parameters of the column kernels (kernels/production/column.metal).
        struct ColumnParams {
            in_dim: u32,
            /// Outputs to store (the padded rows are skipped).
            out_dim: u32,
            /// Activation rows, at most the kernel's R.
            rows: u32,
            /// Floats between activation rows.
            in_stride: u32,
            /// Floats between output rows.
            out_stride: u32,
            /// Code words of one expert matrix.
            expert_words: u32,
            /// Scales of one expert matrix.
            expert_meta: u32,
            /// Experts per activation row.
            used: u32,
        }
    }
}
