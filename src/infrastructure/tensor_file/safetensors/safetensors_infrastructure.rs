use std::collections::BTreeMap;

use safetensors::SafeTensors;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::tensor_file_infrastructure_interface::TensorFileInfrastructureInterface;
use crate::domain::model::model_tensor_file_types::TensorFileLayout;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;
use crate::infrastructure::tensor_file::tensor_file_error_code::TENSOR_FILE_INVALID;

/// The safetensors reader of the `safetensors` crate.
pub struct SafetensorsInfrastructure;

impl SafetensorsInfrastructure {
    /// The little-endian `u64` that starts the file: the length of the JSON header that follows it.
    const LENGTH_BYTES: usize = 8;
}

impl TensorFileInfrastructureInterface for SafetensorsInfrastructure {
    fn read(&self, bytes: &[u8]) -> Result<TensorFileLayout, AppError> {
        let (header, metadata) = SafeTensors::read_metadata(bytes).or_fail(TENSOR_FILE_INVALID, || "invalid safetensors header".to_owned())?;
        let data_start = Self::LENGTH_BYTES + header;
        // The crate keeps its tensors in a hash map: the names are sorted here, as V1 read them.
        let tensors = metadata
            .tensors()
            .into_iter()
            .map(|(name, info)| {
                let (start, end) = info.data_offsets;
                (name, TensorFileTensor::new(info.dtype.to_string(), info.shape.clone(), data_start + start..data_start + end))
            })
            .collect::<BTreeMap<_, _>>();
        Ok(TensorFileLayout::new(tensors))
    }
}
