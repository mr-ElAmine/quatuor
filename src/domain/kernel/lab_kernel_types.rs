use std::fmt;

use strum::EnumCount;

use crate::domain::kernel::kernel_format_types::FragFormat;
use crate::domain::kernel::kernel_format_types::FragTile;

/// A lab kernel: one function of `quatuor-lab.metallib`, for the `lab` experiments only. Only the kernels the library
/// holds can be named.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LabKernel {
    /// `lab.metal`.
    Machine(MachineKernel),
    /// `linear.metal`: `linear_{format}_{tile}`.
    Linear(LinearFormat, LinearTile),
    /// `column_mma.metal`: `column_mma_{format}_{tile}`.
    ColumnMma(FragFormat, FragTile),
}

/// The machine probes of `lab.metal`: `lab_` and the variant's name.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case", prefix = "lab_")]
pub enum MachineKernel {
    FmaPeak,
    FmaPeak8,
    FmaPeak8Half,
    LaneProbe,
    MmaPeak,
    MmaPeak4,
    MmaPeak4Half,
    MmaPeak4Mixed,
    Noop,
    ReadStream,
}

/// The weight formats of the linear kernels: the column formats and `iq4_nl`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum LinearFormat {
    Bf16,
    F32,
    Iq1M,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq4Nl,
    #[strum(serialize = "q4_k")]
    Q4K,
    #[strum(serialize = "q5_k")]
    Q5K,
    Q8_0,
}

/// The tile of a linear kernel: `8 nt` outputs by `8 rt` token rows; every pair but `nt4_rt4` exists.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum LinearTile {
    Nt1Rt1,
    Nt1Rt2,
    Nt1Rt4,
    Nt2Rt1,
    Nt2Rt2,
    Nt2Rt4,
    Nt4Rt1,
    Nt4Rt2,
}

impl LinearTile {
    /// V1 measures smaller row tiles first, then smaller output tiles.
    pub const BY_ROWS: [Self; 8] = [Self::Nt1Rt1, Self::Nt2Rt1, Self::Nt4Rt1, Self::Nt1Rt2, Self::Nt2Rt2, Self::Nt4Rt2, Self::Nt1Rt4, Self::Nt2Rt4];
    pub const fn dimensions(self) -> (usize, usize) {
        match self {
            Self::Nt1Rt1 => (1, 1),
            Self::Nt2Rt1 => (2, 1),
            Self::Nt4Rt1 => (4, 1),
            Self::Nt1Rt2 => (1, 2),
            Self::Nt2Rt2 => (2, 2),
            Self::Nt4Rt2 => (4, 2),
            Self::Nt1Rt4 => (1, 4),
            Self::Nt2Rt4 => (2, 4),
        }
    }
}

impl LabKernel {
    /// The lab kernels: the length of the lab pipeline table.
    pub const COUNT: usize = Self::COLUMN_MMA + FragFormat::COUNT * FragTile::COUNT;

    /// The first index of the linear kernels, after the machine probes.
    const LINEAR: usize = MachineKernel::COUNT;

    /// The first index of the `column_mma` kernels.
    const COLUMN_MMA: usize = Self::LINEAR + LinearFormat::COUNT * LinearTile::COUNT;

    /// The kernel's place in the lab pipeline table: a dense bijection onto `0..COUNT`.
    pub const fn index(self) -> usize {
        match self {
            Self::Machine(kernel) => kernel as usize,
            Self::Linear(format, tile) => Self::LINEAR + format as usize * LinearTile::COUNT + tile as usize,
            Self::ColumnMma(format, tile) => Self::COLUMN_MMA + format as usize * FragTile::COUNT + tile as usize,
        }
    }

    /// The kernel whose `index` is `index`; `None` from `COUNT` on.
    #[cfg(test)]
    pub fn from_index(index: usize) -> Option<Self> {
        Some(match index {
            0..Self::LINEAR => Self::Machine(MachineKernel::from_repr(index)?),
            Self::LINEAR..Self::COLUMN_MMA => {
                let at = index - Self::LINEAR;
                Self::Linear(LinearFormat::from_repr(at / LinearTile::COUNT)?, LinearTile::from_repr(at % LinearTile::COUNT)?)
            }
            Self::COLUMN_MMA..Self::COUNT => {
                let at = index - Self::COLUMN_MMA;
                Self::ColumnMma(FragFormat::from_repr(at / FragTile::COUNT)?, FragTile::from_repr(at % FragTile::COUNT)?)
            }
            _ => return None,
        })
    }
}

impl fmt::Display for LabKernel {
    /// The Metal function name, written without allocating.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Machine(kernel) => write!(formatter, "{kernel}"),
            Self::Linear(format, tile) => write!(formatter, "linear_{format}_{tile}"),
            Self::ColumnMma(format, tile) => write!(formatter, "column_mma_{format}_{tile}"),
        }
    }
}
