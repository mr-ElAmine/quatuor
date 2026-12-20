use std::path::PathBuf;

use crate::domain::settings::lab_settings_types::LabSettings;
use crate::domain::settings::lab_settings_types::{Experiment, Family as LabFamily, Variant as LabVariant};

#[derive(clap::Args)]
pub struct LabSchema {
    #[command(subcommand)]
    experiment: LabCommand,
    /// Journal that receives the results.
    #[arg(long, global = true, default_value = "mesures/journal.jsonl")]
    journal: PathBuf,
    /// Timed runs of each point.
    #[arg(long, global = true, default_value_t = 7)]
    repeats: usize,
}

#[derive(clap::Subcommand)]
enum LabCommand {
    /// The device, and the lane layout of a simdgroup matrix.
    Device,
    /// Read bandwidth of the GPU.
    Bandwidth {
        /// Size of the buffer to read, in MiB.
        #[arg(long, default_value_t = 1024)]
        mebibytes: usize,
    },
    /// Fixed cost of a dispatch and of a command buffer.
    Dispatch {
        #[arg(long, default_value_t = 1000)]
        count: usize,
    },
    /// Arithmetic peak with operands in registers.
    Peak,
    /// Wait of a tiny GPU task sent at a steady pace: a proxy of display fluidity while
    /// another process (the server) keeps the GPU busy.
    Fluidity {
        /// Duration of the measure.
        #[arg(long, default_value_t = 30.0)]
        seconds: f64,
        /// Interval between two probes, in milliseconds.
        #[arg(long, default_value_t = 16.0)]
        interval: f64,
    },
    /// Cost of a slot's snapshot and restore, and whether the stream resumes exactly: the
    /// server's reuse of prompt prefixes rests on it.
    Snapshot {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Text whose tokens the stream reads.
        #[arg(long)]
        text: PathBuf,
        /// Tokens read before the snapshot.
        #[arg(long, default_value_t = 600)]
        head: usize,
        /// Tokens read after it, in one cycle.
        #[arg(long, default_value_t = 100)]
        tail: usize,
    },
    #[command(
        about = "Reads a long text past the indexer's top_k tokens, then recomputes on the CPU what the indexer kernels wrote for the last QSA layer of the last cycle"
    )]
    Indexer {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Text whose tokens the stream reads.
        #[arg(long)]
        text: PathBuf,
        /// Tokens read.
        #[arg(long, default_value_t = 3000)]
        tokens: usize,
        /// Rows per cycle.
        #[arg(long, default_value_t = 256)]
        rows: usize,
    },
    /// The highest logits of the next token after a text, read in cycles of `rows` rows: how
    /// close the greedy choice is to a tie.
    Top {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Text whose tokens the stream reads.
        #[arg(long)]
        text: PathBuf,
        /// Rows per cycle.
        #[arg(long, default_value_t = 256)]
        rows: usize,
        /// Logits shown.
        #[arg(long, default_value_t = 5)]
        count: usize,
        /// Also write the logits of every row of the last cycle to this file (f32, row after
        /// row), to compare two builds offline.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Keep the dense weights in float: the reference of the half kernels.
        #[arg(long)]
        float_dense: bool,
    },
    /// Cost of a GGUF linear map against the number of activation rows.
    Linear {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Tensor to apply.
        #[arg(long, default_value = "blk.0.attn_qkv_gate.weight")]
        tensor: String,
        /// Row counts to measure.
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8,16,24,32,48,64")]
        rows: Vec<usize>,
    },
    /// Cost of a column kernel on re-laid weights against the number of rows.
    Column {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Tensor to apply.
        #[arg(long, default_value = "blk.10.ffn_gate_exps.weight")]
        tensor: String,
        /// Row counts to measure.
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
        rows: Vec<usize>,
        /// Measure the expert kernel on this many activation rows of 8 experts each instead.
        #[arg(long)]
        expert_rows: Option<usize>,
        /// SIMD groups per threadgroup, which split the super-blocks.
        #[arg(long, default_value_t = 4)]
        simd_groups: usize,
        /// Variants of the kernel, measured in turns.
        #[arg(long, value_enum, value_delimiter = ',', default_value = "base")]
        variant: Vec<Variant>,
        /// The kernel family of a dense product.
        #[arg(long, value_enum, default_value = "column")]
        family: Family,
        /// Row tiles of 8 per threadgroup of the register kernel (`frag`); by default 1 up
        /// to 8 rows, else 2.
        #[arg(long)]
        tiles: Option<usize>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Family {
    /// One lane per output column, scalar products (1 to 8 rows).
    Column,
    /// Matrix tiles of 8 x 8 on a decoded tile in threadgroup memory.
    Mma,
    /// Matrix tiles of 8 x 8 filled in registers, the weights as left operand.
    Frag,
    /// Tiles of 64 rows by 64 columns, the weights decoded once per step into threadgroup memory.
    Stage,
}

/// A variant of a column kernel: the variants of a measure take turns.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Variant {
    /// The kernel itself.
    Base,
    /// Its form on half inputs, the kernel name with `_h` (register kernels, `frag`).
    H,
}

impl From<Family> for LabFamily {
    fn from(value: Family) -> Self {
        match value {
            Family::Column => Self::Column,
            Family::Mma => Self::Mma,
            Family::Frag => Self::Frag,
            Family::Stage => Self::Stage,
        }
    }
}

impl From<Variant> for LabVariant {
    fn from(value: Variant) -> Self {
        match value {
            Variant::Base => Self::Base,
            Variant::H => Self::H,
        }
    }
}

impl LabSchema {
    pub fn into_settings(self) -> LabSettings {
        LabSettings::new(
            match self.experiment {
                LabCommand::Device => Experiment::Device,
                LabCommand::Bandwidth { mebibytes } => Experiment::Bandwidth { mebibytes },
                LabCommand::Dispatch { count } => Experiment::Dispatch { count },
                LabCommand::Peak => Experiment::Peak,
                LabCommand::Fluidity { seconds, interval } => Experiment::Fluidity { seconds, interval },
                LabCommand::Snapshot { target, text, head, tail } => Experiment::Snapshot { target, text, head, tail },
                LabCommand::Indexer { target, text, tokens, rows } => Experiment::Indexer { target, text, tokens, rows },
                LabCommand::Top { target, text, rows, count, dump, float_dense } => Experiment::Top { target, text, rows, count, dump, float_dense },
                LabCommand::Linear { target, tensor, rows } => Experiment::Linear { target, tensor, rows },
                LabCommand::Column { target, tensor, rows, expert_rows, simd_groups, variant, family, tiles } => Experiment::Column {
                    target,
                    tensor,
                    rows,
                    expert_rows,
                    simd_groups,
                    variant: variant.into_iter().map(Into::into).collect(),
                    family: family.into(),
                    tiles,
                },
            },
            self.journal,
            self.repeats,
        )
    }
}
