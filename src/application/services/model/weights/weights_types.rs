use crate::application::services::model::weights::weights_error_code::WEIGHTS_SHAPE_INVALID;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_format_types::ColumnFormat;
use crate::domain::model::model_types::RowSelection;
use crate::domain::model::model_types::TensorRef;

/// A tensor to put on the GPU, and the file that gives its values.
#[derive(Clone, Copy)]
pub enum WeightSource<'a> {
    /// A tensor of the target: a matrix, a stack of expert matrices, or a vector.
    Target(&'a dyn TargetFileServiceInterface, &'a TensorRef),
    /// The listed rows of a matrix of the target, in their order: the draft's head (V1 `src/engine/draft.rs:231-234`).
    TargetRows(&'a dyn TargetFileServiceInterface, &'a TensorRef, &'a [u32]),
    /// A tensor of the draft.
    Draft(&'a dyn DraftFileServiceInterface, &'a TensorRef),
}

/// A matrix in the codes arena, with its scale plane in the scales arena: one matrix, or `experts` matrices of `rows`
/// rows each (V1 `Matrix`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightMatrix {
    format: ColumnFormat,
    columns: usize,
    rows: usize,
    experts: usize,
    codes_offset: usize,
    scales_offset: usize,
    words: usize,
    scales: usize,
}

/// The output slices of one repack job: the code words and the scales of one matrix, or of one expert of a stack.
pub type WeightJob<'v> = (&'v mut [u32], &'v mut [u16]);

/// Where a tensor lies on the GPU, and its shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightHandle {
    Matrix(WeightMatrix),
    /// A vector of `count` floats at byte `offset` of the vectors arena.
    Vector {
        offset: usize,
        count: usize,
    },
}

/// The places of a model's weights: one handle per source, in their order, and the byte length of each arena.
#[derive(Debug)]
pub struct WeightLayout {
    handles: Vec<WeightHandle>,
    codes: usize,
    scales: usize,
    vectors: usize,
}

/// A model's weights on the GPU: the codes, scales and vectors arenas, and the handle of each source in its order.
pub struct WeightArenas<A: GpuInfrastructureInterface> {
    codes: A::Buffer,
    scales: A::Buffer,
    vectors: A::Buffer,
    handles: Vec<WeightHandle>,
}

impl<'a> WeightSource<'a> {
    /// The tensor that gives the values.
    pub fn tensor(self) -> &'a TensorRef {
        match self {
            Self::Target(_, tensor) | Self::TargetRows(_, tensor, _) | Self::Draft(_, tensor) => tensor,
        }
    }

    /// Re-laid as a matrix, or a stack of expert matrices; else converted to f32.
    pub fn is_matrix(self) -> bool {
        matches!(self, Self::TargetRows(..)) || self.tensor().is_matrix()
    }

    /// The row length, the rows of one expert and the experts of a matrix: a 3-D tensor stacks `dims[2]` experts.
    pub fn shape(self) -> Result<(usize, usize, usize), AppError> {
        let tensor = self.tensor();
        if let Self::TargetRows(_, _, rows) = self {
            return Ok((tensor.row_len(), rows.len(), 1));
        }
        let experts = match tensor.dims() {
            [_, _, experts] => *experts,
            _ => 1,
        };
        let rows = tensor.rows().checked_div(experts).or_fail(WEIGHTS_SHAPE_INVALID, || format!("tensor {} stacks no expert", tensor.name()))?;
        Ok((tensor.row_len(), rows, experts))
    }

    /// The values of a vector: as many as its dims hold.
    pub fn count(self) -> usize {
        self.tensor().dims().iter().product()
    }

    /// Re-lays expert `expert` of the matrix, its only matrix when it has no experts, into `codes` and `scales`.
    pub fn repack(self, expert: usize, codes: &mut [u32], scales: &mut [u16]) -> Result<(), AppError> {
        match self {
            Self::Target(file, tensor) if tensor.dims().len() == 3 => file.repack(tensor, RowSelection::Expert(expert), codes, scales),
            Self::Target(file, tensor) => file.repack(tensor, RowSelection::All, codes, scales),
            Self::TargetRows(file, tensor, rows) => file.repack(tensor, RowSelection::Rows(rows), codes, scales),
            Self::Draft(file, tensor) => file.repack(tensor, codes, scales),
        }
    }

    /// Converts the vector to f32 into `out`.
    pub fn dequantize(self, out: &mut [f32]) -> Result<(), AppError> {
        match self {
            Self::Target(file, tensor) | Self::TargetRows(file, tensor, _) => file.dequantize(tensor, out),
            Self::Draft(file, tensor) => {
                tensor.format().dequantize(file.bytes(tensor), out);
                Ok(())
            }
        }
    }
}

impl WeightMatrix {
    /// A matrix of `experts` stacks of `rows` rows of `columns` weights, whose code words start at byte `codes_offset`
    /// of the codes arena and whose scales start at byte `scales_offset` of the scales arena; `words` and `scales` give
    /// the plane sizes of one expert.
    pub fn new(
        format: ColumnFormat,
        columns: usize,
        rows: usize,
        experts: usize,
        codes_offset: usize,
        scales_offset: usize,
        words: usize,
        scales: usize,
    ) -> Self {
        Self { format, columns, rows, experts, codes_offset, scales_offset, words, scales }
    }

    /// The format's name in the column, glu and expert kernels.
    pub fn format(&self) -> ColumnFormat {
        self.format
    }

    /// The row length: the weights of one row.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// The rows of one expert, of the whole matrix when it has no experts.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// `rows` padded to a multiple of 32.
    pub fn padded_rows(&self) -> usize {
        self.rows.next_multiple_of(32)
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Byte offset of the code words in the codes arena.
    pub fn codes_offset(&self) -> usize {
        self.codes_offset
    }

    /// Byte offset of the scale plane in the scales arena; 0 for a format without one.
    pub fn scales_offset(&self) -> usize {
        self.scales_offset
    }

    /// Code words of one expert, of the whole matrix when it has no experts.
    pub fn words(&self) -> usize {
        self.words
    }

    /// 16-bit scales of one expert.
    pub fn scales(&self) -> usize {
        self.scales
    }
}

impl WeightLayout {
    /// The handles of the sources in their order, and the byte lengths of the codes, scales and vectors arenas.
    pub fn new(handles: Vec<WeightHandle>, codes: usize, scales: usize, vectors: usize) -> Self {
        Self { handles, codes, scales, vectors }
    }

    /// One handle per source, in their order.
    pub fn handles(&self) -> &[WeightHandle] {
        &self.handles
    }

    /// The byte lengths of the codes, scales and vectors arenas.
    pub fn lengths(&self) -> (usize, usize, usize) {
        (self.codes, self.scales, self.vectors)
    }

    /// The handles, once the arenas are filled.
    pub fn into_handles(self) -> Vec<WeightHandle> {
        self.handles
    }
}

impl<A: GpuInfrastructureInterface> WeightArenas<A> {
    pub fn new(codes: A::Buffer, scales: A::Buffer, vectors: A::Buffer, handles: Vec<WeightHandle>) -> Self {
        Self { codes, scales, vectors, handles }
    }

    /// The codes, scales and vectors arenas, then the handle of each source in its order.
    pub fn into_parts(self) -> (A::Buffer, A::Buffer, A::Buffer, Vec<WeightHandle>) {
        (self.codes, self.scales, self.vectors, self.handles)
    }
}
