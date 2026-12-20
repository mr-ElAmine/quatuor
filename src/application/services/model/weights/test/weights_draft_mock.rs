use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::model::model_types::DraftConfig;
use crate::domain::model::model_types::DraftShape;
use crate::domain::model::model_types::TensorRef;
use crate::test::error_code_fixture::TEST_FAILED;

/// A draft whose repack marks every code word and scale with the tensor's place among its tensors, plus one, and fails
/// on the tensor named `failing`; every vector reads as bfloat16 ones.
pub struct WeightsDraftMock {
    config: DraftConfig,
    tensors: Vec<TensorRef>,
    failing: &'static str,
    ones: Vec<u8>,
}

impl WeightsDraftMock {
    /// bfloat16 1.0, little-endian.
    const ONE: [u8; 2] = [0x80, 0x3f];

    pub fn new(tensors: Vec<TensorRef>, failing: &'static str) -> Self {
        let config = DraftConfig::new(DraftShape::new(1, 256, 1, 1, 256, 256, 1e-6, 1e6), Vec::new(), 0, 1, 1);
        let largest = tensors.iter().map(|tensor| tensor.range().len()).max().unwrap_or(0);
        Self { config, tensors, failing, ones: Self::ONE.repeat(largest / 2) }
    }

    /// The mark of the repacked words and scales of `tensor`.
    pub fn mark(&self, tensor: &TensorRef) -> u32 {
        self.tensors.iter().position(|known| known == tensor).unwrap() as u32 + 1
    }
}

impl DraftFileServiceInterface for WeightsDraftMock {
    fn tensors(&self) -> &[TensorRef] {
        &self.tensors
    }

    fn bytes(&self, tensor: &TensorRef) -> &[u8] {
        &self.ones[..tensor.range().len()]
    }

    fn repack(&self, tensor: &TensorRef, codes: &mut [u32], scales: &mut [u16]) -> Result<(), AppError> {
        if tensor.name() == self.failing {
            return Err(AppError::new(TEST_FAILED, format!("cannot repack {}", tensor.name())));
        }
        codes.fill(self.mark(tensor));
        scales.fill(self.mark(tensor) as u16);
        Ok(())
    }

    fn config(&self) -> &DraftConfig {
        &self.config
    }
}
