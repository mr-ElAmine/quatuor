use crate::domain::app_error::app_error_types::AppError;
use crate::domain::model::model_types::ModelConfig;
use crate::domain::model::model_types::RowSelection;
use crate::domain::model::model_types::TensorRef;
use crate::domain::model::model_vocabulary_types::TokenizerVocabulary;

/// The target's GGUF for the loaders and the engine: its hyperparameters, its vocabulary, the tensors the engine
/// loads, and the rows of the two embedding tables, which stay in the mapping.
pub trait TargetFileServiceInterface: Send + Sync {
    fn config(&self) -> &ModelConfig;

    /// The tensors the engine loads, in name order (V1 `wanted`).
    fn tensors(&self) -> &[TensorRef];

    /// Re-lays the `selection` rows of a matrix into the column layout, into `codes` and `scales` (zeroed, sized
    /// for the rows padded to a multiple of 32).
    fn repack(&self, tensor: &TensorRef, selection: RowSelection<'_>, codes: &mut [u32], scales: &mut [u16]) -> Result<(), AppError>;

    /// Dequantizes a whole tensor (a vector of the loaders) into `out`.
    fn dequantize(&self, tensor: &TensorRef, out: &mut [f32]) -> Result<(), AppError>;

    /// The token embedding row of `token`, in f32.
    fn embedding_row(&self, token: u32, out: &mut [f32]) -> Result<(), AppError>;

    /// The PLE table rows `rows`, one per head (`Ple::rows`), side by side in `out`.
    fn ple_rows(&self, rows: &[usize], out: &mut [f32]) -> Result<(), AppError>;

    /// Asks the system to start reading the embedding row of `token` and the PLE table rows `rows` without waiting,
    /// so that the reads of many scattered rows overlap.
    fn prefetch(&self, token: u32, rows: &[usize]) -> Result<(), AppError>;

    fn vocabulary(&self) -> &TokenizerVocabulary;
}
