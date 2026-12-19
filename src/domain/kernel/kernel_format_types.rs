/// The weight formats of the column, glu and expert kernels: the strings of V1's `Matrix::kernel`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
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
