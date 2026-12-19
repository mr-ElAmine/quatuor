use std::collections::BTreeMap;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gguf_infrastructure_interface::GgufInfrastructureInterface;
use crate::domain::model::model_gguf_types::GgufLayout;
use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::infrastructure::gguf::gguf_error_code::GGUF_FORMAT_INVALID;
use crate::infrastructure::gguf::gguf_error_code::GGUF_MAGIC_INVALID;
use crate::infrastructure::gguf::v1_reader::v1_reader_cursor_types::GgufCursor;

/// V1's GGUF reader, kept by the S7 gate of spec decision 9: binrw read the same values 44 % slower.
pub struct V1ReaderInfrastructure;

impl V1ReaderInfrastructure {
    const MAGIC: &[u8; 4] = b"GGUF";
}

impl GgufInfrastructureInterface for V1ReaderInfrastructure {
    fn read(&self, bytes: &[u8]) -> Result<GgufLayout, AppError> {
        let mut reader = GgufCursor::new(bytes);
        if reader.take(4)? != Self::MAGIC {
            return Err(AppError::new(GGUF_MAGIC_INVALID, "not a GGUF file"));
        }
        let version = reader.u32()?;
        if version != 3 {
            return Err(AppError::new(GGUF_FORMAT_INVALID, format!("unsupported GGUF version {version}")));
        }
        let tensor_count = reader.u64()? as usize;
        let kv_count = reader.u64()? as usize;
        let mut meta = BTreeMap::new();
        for _ in 0..kv_count {
            let key = reader.string()?;
            let ty = reader.u32()?;
            let value = reader.value(ty)?;
            // A repeated key keeps its first value.
            meta.entry(key).or_insert(value);
        }
        // A count past the file only reserves the first million records.
        let mut tensors = Vec::with_capacity(tensor_count.min(1 << 20));
        for _ in 0..tensor_count {
            let name = reader.string()?;
            let n_dims = reader.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims.min(1 << 20));
            for _ in 0..n_dims {
                dims.push(reader.u64()?);
            }
            let ty = reader.u32()?;
            let relative = reader.u64()?;
            tensors.push(GgufTensorRecord::new(name, dims, ty, relative));
        }
        Ok(GgufLayout::new(meta, tensors, reader.position() as u64))
    }
}
