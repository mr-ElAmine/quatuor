use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Family {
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
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// The kernel itself.
    Base,
    /// Its form on half inputs, the kernel name with `_h` (register kernels, `frag`).
    H,
}

pub enum Experiment {
    Device,
    Bandwidth {
        mebibytes: usize,
    },
    Dispatch {
        count: usize,
    },
    Peak,
    Fluidity {
        seconds: f64,
        interval: f64,
    },
    Snapshot {
        target: PathBuf,
        text: PathBuf,
        head: usize,
        tail: usize,
    },
    Indexer {
        target: PathBuf,
        text: PathBuf,
        tokens: usize,
        rows: usize,
    },
    Top {
        target: PathBuf,
        text: PathBuf,
        rows: usize,
        count: usize,
        dump: Option<PathBuf>,
        float_dense: bool,
    },
    Linear {
        target: PathBuf,
        tensor: String,
        rows: Vec<usize>,
    },
    Column {
        target: PathBuf,
        tensor: String,
        rows: Vec<usize>,
        expert_rows: Option<usize>,
        simd_groups: usize,
        variant: Vec<Variant>,
        family: Family,
        tiles: Option<usize>,
    },
}

pub struct LabSettings {
    experiment: Experiment,
    journal: PathBuf,
    repeats: usize,
}

impl LabSettings {
    pub fn new(experiment: Experiment, journal: PathBuf, repeats: usize) -> Self {
        Self { experiment, journal, repeats }
    }

    pub fn experiment(&self) -> &Experiment {
        &self.experiment
    }

    pub fn journal(&self) -> &std::path::Path {
        &self.journal
    }

    pub fn repeats(&self) -> usize {
        self.repeats
    }
}
