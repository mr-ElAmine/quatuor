/// The weight formats of the column, glu and expert kernels: the strings of V1's `Matrix::kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum ColumnFormat {
    Bf16,
    F32,
    Iq1M,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    #[strum(serialize = "q4_k")]
    Q4K,
    #[strum(serialize = "q5_k")]
    Q5K,
    Q8_0,
}

/// The formats of the fragment and stage kernels: the float and block formats, no iq format.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum FragFormat {
    Bf16,
    F32,
    #[strum(serialize = "q4_k")]
    Q4K,
    #[strum(serialize = "q5_k")]
    Q5K,
    Q8_0,
}

/// The formats of the fragment kernels that decode their weights in half precision: the block formats.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum FragHalfFormat {
    #[strum(serialize = "q4_k")]
    Q4K,
    #[strum(serialize = "q5_k")]
    Q5K,
    Q8_0,
}

/// The formats of the expert kernels that multiply in half precision, and of the stage and thin expert kernels.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum ExpertHalfFormat {
    Iq1M,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
}

/// The token rows a column or glu kernel reads at once: `_r1` to `_r8`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum ColumnRows {
    R1,
    R2,
    R4,
    R8,
}

/// The blocks of 8 token rows a fragment kernel reads at once: `_rb1`, `_rb2`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum FragTile {
    Rb1,
    Rb2,
}

/// The blocks of 8 token rows a half-precision fragment kernel reads at once: `_rb1` to `_rb4`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum FragHalfTile {
    Rb1,
    Rb2,
    Rb3,
    Rb4,
}

/// The pairs a grouped expert kernel takes from one expert at a time. `Display` writes the name's suffix: none for 4,
/// `_b8` for 8.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
pub enum ExpertBatch {
    #[strum(serialize = "")]
    B4,
    #[strum(serialize = "_b8")]
    B8,
}

/// The expert matrix a stage or thin expert kernel multiplies (V1's `PART`: 0 gate, 1 up, 2 down).
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum ExpertPart {
    Gate,
    Up,
    Down,
}

impl ColumnFormat {
    /// The format of the fragment and stage kernels: the float and block formats (V1 `TILE_FORMATS`).
    pub const fn frag(self) -> Option<FragFormat> {
        match self {
            Self::Bf16 => Some(FragFormat::Bf16),
            Self::F32 => Some(FragFormat::F32),
            Self::Q4K => Some(FragFormat::Q4K),
            Self::Q5K => Some(FragFormat::Q5K),
            Self::Q8_0 => Some(FragFormat::Q8_0),
            Self::Iq1M | Self::Iq2S | Self::Iq2Xs | Self::Iq2Xxs => None,
        }
    }

    /// The format of the fragment kernels that decode their weights in half precision: the block formats (V1
    /// `HALF_TILE_FORMATS`).
    pub const fn frag_half(self) -> Option<FragHalfFormat> {
        match self {
            Self::Q4K => Some(FragHalfFormat::Q4K),
            Self::Q5K => Some(FragHalfFormat::Q5K),
            Self::Q8_0 => Some(FragHalfFormat::Q8_0),
            Self::Bf16 | Self::F32 | Self::Iq1M | Self::Iq2S | Self::Iq2Xs | Self::Iq2Xxs => None,
        }
    }

    /// The format of the half-precision, stage and thin expert kernels: the iq formats (V1 `STAGE_EXPERT_FORMATS`).
    pub const fn expert_half(self) -> Option<ExpertHalfFormat> {
        match self {
            Self::Iq1M => Some(ExpertHalfFormat::Iq1M),
            Self::Iq2S => Some(ExpertHalfFormat::Iq2S),
            Self::Iq2Xs => Some(ExpertHalfFormat::Iq2Xs),
            Self::Iq2Xxs => Some(ExpertHalfFormat::Iq2Xxs),
            Self::Bf16 | Self::F32 | Self::Q4K | Self::Q5K | Self::Q8_0 => None,
        }
    }
}

impl FragHalfFormat {
    /// The same format among the formats of the fragment and stage kernels.
    pub const fn frag(self) -> FragFormat {
        match self {
            Self::Q4K => FragFormat::Q4K,
            Self::Q5K => FragFormat::Q5K,
            Self::Q8_0 => FragFormat::Q8_0,
        }
    }
}

impl ColumnRows {
    /// The fewest rows a column kernel reads at once that hold `rows` rows, `rows` being 1 to 8: V1's
    /// `rows.next_power_of_two()`.
    pub const fn covering(rows: usize) -> Self {
        match rows {
            0 | 1 => Self::R1,
            2 => Self::R2,
            3 | 4 => Self::R4,
            _ => Self::R8,
        }
    }

    /// The column or glu kernel that reads exactly `count` rows at once, the inverse of `count`: none past 8 rows or
    /// for a count that is not a power of two.
    pub const fn from_count(count: usize) -> Option<Self> {
        match count {
            1 => Some(Self::R1),
            2 => Some(Self::R2),
            4 => Some(Self::R4),
            8 => Some(Self::R8),
            _ => None,
        }
    }

    /// The rows the kernel reads at once: 1, 2, 4 or 8.
    pub const fn count(self) -> usize {
        match self {
            Self::R1 => 1,
            Self::R2 => 2,
            Self::R4 => 4,
            Self::R8 => 8,
        }
    }
}
