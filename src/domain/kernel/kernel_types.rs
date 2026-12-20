use std::fmt;

use strum::EnumCount;

use crate::domain::kernel::kernel_format_types::ColumnFormat;
use crate::domain::kernel::kernel_format_types::ColumnRows;
use crate::domain::kernel::kernel_format_types::ExpertBatch;
use crate::domain::kernel::kernel_format_types::ExpertHalfFormat;
use crate::domain::kernel::kernel_format_types::ExpertPart;
use crate::domain::kernel::kernel_format_types::FragFormat;
use crate::domain::kernel::kernel_format_types::FragHalfFormat;
use crate::domain::kernel::kernel_format_types::FragHalfTile;
use crate::domain::kernel::kernel_format_types::FragTile;

/// A production kernel: one function of `quatuor.metallib`. Only the kernels the library holds can be named.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// `model.metal`.
    Model(ModelKernel),
    /// `draft.metal`.
    Draft(DraftKernel),
    /// `column.metal`.
    Column(ColumnKernel),
}

/// The kernels of `model.metal`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum ModelKernel {
    Argmax,
    Capture,
    GatherRows,
    GdnConv,
    GdnConvCommit,
    GdnGate,
    GdnPrep,
    GdnReplay,
    GdnStep,
    HcAct,
    HcCombine,
    HcCombineShared,
    HcMix,
    HcNorm,
    HcTap,
    MoeCount,
    MoePlace,
    MoeRoute,
    MoeScan,
    MoeSum,
    PleApply,
    PleCommit,
    PleNorm,
    QsaAttend,
    QsaCombine,
    QsaIndexPool,
    QsaIndexPrep,
    QsaIndexScore,
    QsaIndexSelect,
    QsaPrep,
    SiluMul,
}

/// The kernels of `draft.metal`.
#[derive(Clone, Copy, PartialEq, Eq, strum::EnumCount, strum::FromRepr, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum DraftKernel {
    DraftAttend,
    DraftNorm,
    DraftSelect,
    DynConv,
    HeadNormRope,
    KvStore,
    TopK,
}

/// The kernels of `column.metal`, by family. The type of each field holds exactly the values the library instantiates.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ColumnKernel {
    /// `column_{format}_{rows}`.
    Rows(ColumnFormat, ColumnRows),
    /// `glu_{format}_{rows}`.
    Glu(ColumnFormat, ColumnRows),
    /// `column_frag_{format}_{tile}`.
    Frag(FragFormat, FragTile),
    /// `column_frag_{format}_{tile}_h`.
    FragHalf(FragHalfFormat, FragHalfTile),
    /// `column_stage_{format}`.
    Stage(FragFormat),
    /// `expert_{format}`.
    Expert(ColumnFormat),
    /// `expert_glu_{format}`.
    ExpertGlu(ColumnFormat),
    /// `expert_down_{format}`.
    ExpertDown(ColumnFormat),
    /// `expert_glu_h_{format}`.
    ExpertGluHalf(ExpertHalfFormat),
    /// `expert_down_h_{format}`.
    ExpertDownHalf(ExpertHalfFormat),
    /// `expert_glu_grouped_{format}{batch}`.
    ExpertGluGrouped(ColumnFormat, ExpertBatch),
    /// `expert_down_grouped_{format}{batch}`.
    ExpertDownGrouped(ColumnFormat, ExpertBatch),
    /// `expert_glu_grouped_h_{format}{batch}`.
    ExpertGluGroupedHalf(ExpertHalfFormat, ExpertBatch),
    /// `expert_down_grouped_h_{format}{batch}`.
    ExpertDownGroupedHalf(ExpertHalfFormat, ExpertBatch),
    /// `expert_stage_{part}_{format}`.
    ExpertStage(ExpertPart, ExpertHalfFormat),
    /// `expert_thin_{part}_{format}`.
    ExpertThin(ExpertPart, ExpertHalfFormat),
}

impl Kernel {
    /// The production kernels: the length of the pipeline table.
    pub const COUNT: usize = ModelKernel::COUNT + DraftKernel::COUNT + ColumnKernel::COUNT;

    /// The kernel's place in the pipeline table: a dense bijection onto `0..COUNT`.
    pub const fn index(self) -> usize {
        match self {
            Self::Model(kernel) => kernel as usize,
            Self::Draft(kernel) => ModelKernel::COUNT + kernel as usize,
            Self::Column(kernel) => ModelKernel::COUNT + DraftKernel::COUNT + kernel.index(),
        }
    }

    /// The kernel whose `index` is `index`; `None` from `COUNT` on.
    #[cfg(test)]
    pub fn from_index(index: usize) -> Option<Self> {
        let Some(draft) = index.checked_sub(ModelKernel::COUNT) else {
            return ModelKernel::from_repr(index).map(Self::Model);
        };
        let Some(column) = draft.checked_sub(DraftKernel::COUNT) else {
            return DraftKernel::from_repr(draft).map(Self::Draft);
        };
        ColumnKernel::from_index(column).map(Self::Column)
    }
}

impl fmt::Display for Kernel {
    /// The Metal function name, written without allocating.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(kernel) => write!(formatter, "{kernel}"),
            Self::Draft(kernel) => write!(formatter, "{kernel}"),
            Self::Column(kernel) => write!(formatter, "{kernel}"),
        }
    }
}

impl ColumnKernel {
    /// The first index of each family after `Rows`, which starts at 0, in the order of the variants.
    const GLU: usize = ColumnFormat::COUNT * ColumnRows::COUNT;
    const FRAG: usize = Self::GLU + ColumnFormat::COUNT * ColumnRows::COUNT;
    const FRAG_HALF: usize = Self::FRAG + FragFormat::COUNT * FragTile::COUNT;
    const STAGE: usize = Self::FRAG_HALF + FragHalfFormat::COUNT * FragHalfTile::COUNT;
    const EXPERT: usize = Self::STAGE + FragFormat::COUNT;
    const EXPERT_GLU: usize = Self::EXPERT + ColumnFormat::COUNT;
    const EXPERT_DOWN: usize = Self::EXPERT_GLU + ColumnFormat::COUNT;
    const EXPERT_GLU_HALF: usize = Self::EXPERT_DOWN + ColumnFormat::COUNT;
    const EXPERT_DOWN_HALF: usize = Self::EXPERT_GLU_HALF + ExpertHalfFormat::COUNT;
    const EXPERT_GLU_GROUPED: usize = Self::EXPERT_DOWN_HALF + ExpertHalfFormat::COUNT;
    const EXPERT_DOWN_GROUPED: usize = Self::EXPERT_GLU_GROUPED + ColumnFormat::COUNT * ExpertBatch::COUNT;
    const EXPERT_GLU_GROUPED_HALF: usize = Self::EXPERT_DOWN_GROUPED + ColumnFormat::COUNT * ExpertBatch::COUNT;
    const EXPERT_DOWN_GROUPED_HALF: usize = Self::EXPERT_GLU_GROUPED_HALF + ExpertHalfFormat::COUNT * ExpertBatch::COUNT;
    const EXPERT_STAGE: usize = Self::EXPERT_DOWN_GROUPED_HALF + ExpertHalfFormat::COUNT * ExpertBatch::COUNT;
    const EXPERT_THIN: usize = Self::EXPERT_STAGE + ExpertPart::COUNT * ExpertHalfFormat::COUNT;

    /// The kernels of `column.metal`.
    const COUNT: usize = Self::EXPERT_THIN + ExpertPart::COUNT * ExpertHalfFormat::COUNT;

    /// The family's first index, plus the fields' place in the family, the first field major.
    const fn index(self) -> usize {
        match self {
            Self::Rows(format, rows) => format as usize * ColumnRows::COUNT + rows as usize,
            Self::Glu(format, rows) => Self::GLU + format as usize * ColumnRows::COUNT + rows as usize,
            Self::Frag(format, tile) => Self::FRAG + format as usize * FragTile::COUNT + tile as usize,
            Self::FragHalf(format, tile) => Self::FRAG_HALF + format as usize * FragHalfTile::COUNT + tile as usize,
            Self::Stage(format) => Self::STAGE + format as usize,
            Self::Expert(format) => Self::EXPERT + format as usize,
            Self::ExpertGlu(format) => Self::EXPERT_GLU + format as usize,
            Self::ExpertDown(format) => Self::EXPERT_DOWN + format as usize,
            Self::ExpertGluHalf(format) => Self::EXPERT_GLU_HALF + format as usize,
            Self::ExpertDownHalf(format) => Self::EXPERT_DOWN_HALF + format as usize,
            Self::ExpertGluGrouped(format, batch) => Self::EXPERT_GLU_GROUPED + format as usize * ExpertBatch::COUNT + batch as usize,
            Self::ExpertDownGrouped(format, batch) => Self::EXPERT_DOWN_GROUPED + format as usize * ExpertBatch::COUNT + batch as usize,
            Self::ExpertGluGroupedHalf(format, batch) => Self::EXPERT_GLU_GROUPED_HALF + format as usize * ExpertBatch::COUNT + batch as usize,
            Self::ExpertDownGroupedHalf(format, batch) => Self::EXPERT_DOWN_GROUPED_HALF + format as usize * ExpertBatch::COUNT + batch as usize,
            Self::ExpertStage(part, format) => Self::EXPERT_STAGE + part as usize * ExpertHalfFormat::COUNT + format as usize,
            Self::ExpertThin(part, format) => Self::EXPERT_THIN + part as usize * ExpertHalfFormat::COUNT + format as usize,
        }
    }

    /// The inverse of `index`.
    #[cfg(test)]
    fn from_index(index: usize) -> Option<Self> {
        Some(match index {
            0..Self::GLU => Self::Rows(ColumnFormat::from_repr(index / ColumnRows::COUNT)?, ColumnRows::from_repr(index % ColumnRows::COUNT)?),
            Self::GLU..Self::FRAG => {
                let at = index - Self::GLU;
                Self::Glu(ColumnFormat::from_repr(at / ColumnRows::COUNT)?, ColumnRows::from_repr(at % ColumnRows::COUNT)?)
            }
            Self::FRAG..Self::FRAG_HALF => {
                let at = index - Self::FRAG;
                Self::Frag(FragFormat::from_repr(at / FragTile::COUNT)?, FragTile::from_repr(at % FragTile::COUNT)?)
            }
            Self::FRAG_HALF..Self::STAGE => {
                let at = index - Self::FRAG_HALF;
                Self::FragHalf(FragHalfFormat::from_repr(at / FragHalfTile::COUNT)?, FragHalfTile::from_repr(at % FragHalfTile::COUNT)?)
            }
            Self::STAGE..Self::EXPERT => Self::Stage(FragFormat::from_repr(index - Self::STAGE)?),
            Self::EXPERT..Self::EXPERT_GLU => Self::Expert(ColumnFormat::from_repr(index - Self::EXPERT)?),
            Self::EXPERT_GLU..Self::EXPERT_DOWN => Self::ExpertGlu(ColumnFormat::from_repr(index - Self::EXPERT_GLU)?),
            Self::EXPERT_DOWN..Self::EXPERT_GLU_HALF => Self::ExpertDown(ColumnFormat::from_repr(index - Self::EXPERT_DOWN)?),
            Self::EXPERT_GLU_HALF..Self::EXPERT_DOWN_HALF => Self::ExpertGluHalf(ExpertHalfFormat::from_repr(index - Self::EXPERT_GLU_HALF)?),
            Self::EXPERT_DOWN_HALF..Self::EXPERT_GLU_GROUPED => Self::ExpertDownHalf(ExpertHalfFormat::from_repr(index - Self::EXPERT_DOWN_HALF)?),
            Self::EXPERT_GLU_GROUPED..Self::EXPERT_DOWN_GROUPED => {
                let at = index - Self::EXPERT_GLU_GROUPED;
                Self::ExpertGluGrouped(ColumnFormat::from_repr(at / ExpertBatch::COUNT)?, ExpertBatch::from_repr(at % ExpertBatch::COUNT)?)
            }
            Self::EXPERT_DOWN_GROUPED..Self::EXPERT_GLU_GROUPED_HALF => {
                let at = index - Self::EXPERT_DOWN_GROUPED;
                Self::ExpertDownGrouped(ColumnFormat::from_repr(at / ExpertBatch::COUNT)?, ExpertBatch::from_repr(at % ExpertBatch::COUNT)?)
            }
            Self::EXPERT_GLU_GROUPED_HALF..Self::EXPERT_DOWN_GROUPED_HALF => {
                let at = index - Self::EXPERT_GLU_GROUPED_HALF;
                Self::ExpertGluGroupedHalf(ExpertHalfFormat::from_repr(at / ExpertBatch::COUNT)?, ExpertBatch::from_repr(at % ExpertBatch::COUNT)?)
            }
            Self::EXPERT_DOWN_GROUPED_HALF..Self::EXPERT_STAGE => {
                let at = index - Self::EXPERT_DOWN_GROUPED_HALF;
                Self::ExpertDownGroupedHalf(ExpertHalfFormat::from_repr(at / ExpertBatch::COUNT)?, ExpertBatch::from_repr(at % ExpertBatch::COUNT)?)
            }
            Self::EXPERT_STAGE..Self::EXPERT_THIN => {
                let at = index - Self::EXPERT_STAGE;
                Self::ExpertStage(ExpertPart::from_repr(at / ExpertHalfFormat::COUNT)?, ExpertHalfFormat::from_repr(at % ExpertHalfFormat::COUNT)?)
            }
            Self::EXPERT_THIN..Self::COUNT => {
                let at = index - Self::EXPERT_THIN;
                Self::ExpertThin(ExpertPart::from_repr(at / ExpertHalfFormat::COUNT)?, ExpertHalfFormat::from_repr(at % ExpertHalfFormat::COUNT)?)
            }
            _ => return None,
        })
    }
}

impl fmt::Display for ColumnKernel {
    /// The Metal function name, written without allocating.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rows(format, rows) => write!(formatter, "column_{format}_{rows}"),
            Self::Glu(format, rows) => write!(formatter, "glu_{format}_{rows}"),
            Self::Frag(format, tile) => write!(formatter, "column_frag_{format}_{tile}"),
            Self::FragHalf(format, tile) => write!(formatter, "column_frag_{format}_{tile}_h"),
            Self::Stage(format) => write!(formatter, "column_stage_{format}"),
            Self::Expert(format) => write!(formatter, "expert_{format}"),
            Self::ExpertGlu(format) => write!(formatter, "expert_glu_{format}"),
            Self::ExpertDown(format) => write!(formatter, "expert_down_{format}"),
            Self::ExpertGluHalf(format) => write!(formatter, "expert_glu_h_{format}"),
            Self::ExpertDownHalf(format) => write!(formatter, "expert_down_h_{format}"),
            Self::ExpertGluGrouped(format, batch) => write!(formatter, "expert_glu_grouped_{format}{batch}"),
            Self::ExpertDownGrouped(format, batch) => write!(formatter, "expert_down_grouped_{format}{batch}"),
            Self::ExpertGluGroupedHalf(format, batch) => write!(formatter, "expert_glu_grouped_h_{format}{batch}"),
            Self::ExpertDownGroupedHalf(format, batch) => write!(formatter, "expert_down_grouped_h_{format}{batch}"),
            Self::ExpertStage(part, format) => write!(formatter, "expert_stage_{part}_{format}"),
            Self::ExpertThin(part, format) => write!(formatter, "expert_thin_{part}_{format}"),
        }
    }
}
