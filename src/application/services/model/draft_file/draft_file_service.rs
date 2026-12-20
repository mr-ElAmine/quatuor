use crate::application::services::model::draft_file::draft_file_error_code::DRAFT_FILE_TENSOR_INVALID;
use crate::application::services::model::draft_file::validation::draft_config_schema::DraftConfigSchema;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::model::model_tensor_file_types::TensorFile;
use crate::domain::model::model_types::DraftConfig;
use crate::domain::model::model_types::TensorRef;
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;

/// The draft's folder: its config.json, and its safetensors file mapped, its tensors in name order.
pub struct DraftFileService {
    config: DraftConfig,
    file: TensorFile,
    tensors: Vec<TensorRef>,
}

impl DraftFileService {
    /// Reads the folder's config.json, then maps its model.safetensors; with `quantize`, the matrices are `Q8_0`, half
    /// the bytes of bfloat16 to read per cycle.
    pub fn open(files: &dyn FilesServiceInterface, tensor_files: &dyn TensorFileServiceInterface, folder: &FilePath, quantize: bool) -> Result<Self, AppError> {
        let path = folder.join("config.json");
        let config = DraftConfigSchema::from_json(&files.read(&path)?, &path)?.into_config()?;
        let file = tensor_files.open(&folder.join("model.safetensors"))?;
        let tensors = file
            .tensors()
            .iter()
            .map(|(name, tensor)| TensorRef::draft(name.clone(), tensor.shape().iter().rev().copied().collect(), quantize, tensor.range()))
            .collect();
        Ok(Self { config, file, tensors })
    }
}

impl DraftFileServiceInterface for DraftFileService {
    fn config(&self) -> &DraftConfig {
        &self.config
    }

    fn tensors(&self) -> &[TensorRef] {
        &self.tensors
    }

    fn repack(&self, tensor: &TensorRef, codes: &mut [u32], scales: &mut [u16]) -> Result<(), AppError> {
        let (in_dim, rows) = (tensor.row_len(), tensor.rows());
        let layout = ColumnMatrix::of(tensor.format())
            .filter(|layout| tensor.is_matrix() && layout.planes(rows, in_dim) == (codes.len(), scales.len()))
            .or_fail(DRAFT_FILE_TENSOR_INVALID, || {
                format!("tensor {} is not a matrix of {} code words and {} scales", tensor.name(), codes.len(), scales.len())
            })?;
        let stored = self.bytes(tensor);
        let quantized;
        let bytes = if tensor.format() == GgmlType::Q8_0 {
            let mut values = vec![0f32; stored.len() / 2];
            GgmlType::Bf16.dequantize(stored, &mut values);
            quantized = GgmlType::quantize_q8_0(&values);
            &quantized
        } else {
            stored
        };
        let row = bytes.len() / rows.max(1);
        layout.repack(in_dim, rows, |r| &bytes[r * row..][..row], codes, scales);
        Ok(())
    }

    fn bytes(&self, tensor: &TensorRef) -> &[u8] {
        self.file.bytes(tensor.range())
    }
}
