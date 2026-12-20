use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::domain::gpu::gpu_types::Bind;

/// A matrix as the linear service reads it: its format and shape, its code words and scales bound in their arenas of
/// the adapter's buffers `B`, and the label part of its dispatches (V1 `kind(name)`).
pub struct LinearMatrix<'a, B> {
    matrix: WeightMatrix,
    codes: Bind<'a, B>,
    scales: Bind<'a, B>,
    part: &'a str,
}

// By hand: a derive would ask `B: Copy`, and a matrix copies only references and offsets.
impl<B> Clone for LinearMatrix<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B> Copy for LinearMatrix<'_, B> {}

impl<'a, B> LinearMatrix<'a, B> {
    /// The matrix whose code words lie in the arena `codes` and whose scales lie in the arena `scales`, at its own
    /// offsets; its dispatches are labelled `part`.
    pub fn new(matrix: WeightMatrix, codes: &'a B, scales: &'a B, part: &'a str) -> Self {
        Self { matrix, codes: Bind::new(codes, matrix.codes_offset()), scales: Bind::new(scales, matrix.scales_offset()), part }
    }

    pub fn matrix(self) -> WeightMatrix {
        self.matrix
    }

    pub fn codes(self) -> Bind<'a, B> {
        self.codes
    }

    pub fn scales(self) -> Bind<'a, B> {
        self.scales
    }

    /// The tensor kind that names the matrix's dispatches in the profile and the skip filter (`attn_q`).
    pub fn part(self) -> &'a str {
        self.part
    }
}
