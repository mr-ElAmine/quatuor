use crate::domain::app_error::app_error_types::AppError;
use crate::domain::model::model_types::DraftConfig;
use crate::domain::model::model_types::TensorRef;

/// The draft's folder for its loader: its config.json and the tensors of its safetensors file.
pub trait DraftFileServiceInterface: Send + Sync {
    fn config(&self) -> &DraftConfig;

    /// Every tensor of the file, in name order, `Q8_0` where V1 quantizes it.
    fn tensors(&self) -> &[TensorRef];

    /// Re-lays a matrix into the column layout, into `codes` and `scales` (zeroed, sized for the rows padded to a
    /// multiple of 32); a `Q8_0` tensor is quantized from its bfloat16 first, as V1.
    fn repack(&self, tensor: &TensorRef, codes: &mut [u32], scales: &mut [u16]) -> Result<(), AppError>;

    /// The bytes of a tensor as the file stores them (bfloat16): the vectors and the selector's codebooks.
    fn bytes(&self, tensor: &TensorRef) -> &[u8];
}
