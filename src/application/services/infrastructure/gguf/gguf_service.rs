use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_KEY_MISSING;
use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_SHARD_INVALID;
use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_SHARD_MISSING;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::gguf_infrastructure_interface::GgufInfrastructureInterface;
use crate::domain::interface::services::files_service_interface::FilesServiceInterface;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::mmap_service_interface::MmapServiceInterface;
use crate::domain::model::model_gguf_types::GgufModel;
use crate::domain::model::model_gguf_types::GgufShard;
use crate::domain::model::model_gguf_types::GgufTensor;
use crate::domain::model::model_gguf_types::GgufValue;

/// GGUF models for the rest of the program: the shards of a folder, mapped and read by the gguf adapter.
pub struct GgufService {
    adapter: Arc<dyn GgufInfrastructureInterface>,
    files: Arc<dyn FilesServiceInterface>,
    mmap: Arc<dyn MmapServiceInterface>,
}

impl GgufService {
    /// The alignment of the data section when the metadata gives none.
    const DEFAULT_ALIGNMENT: u64 = 32;

    pub fn new(adapter: Arc<dyn GgufInfrastructureInterface>, files: Arc<dyn FilesServiceInterface>, mmap: Arc<dyn MmapServiceInterface>) -> Self {
        Self { adapter, files, mmap }
    }

    /// Adds one shard: its keys that are new, then its tensors, placed after its aligned header, in file order.
    fn read_shard(
        &self,
        shard: usize,
        bytes: &[u8],
        metadata: &mut BTreeMap<String, GgufValue>,
        tensors: &mut BTreeMap<String, GgufTensor>,
    ) -> Result<(), AppError> {
        let (keys, records, header_end) = self.adapter.read(bytes)?.into_parts();
        for (key, value) in keys {
            metadata.entry(key).or_insert(value);
        }
        // The alignment is the first shard's that gives one, as V1 read it from the keys gathered so far.
        let alignment = metadata.get("general.alignment").and_then(GgufValue::as_u64).unwrap_or(Self::DEFAULT_ALIGNMENT);
        let data_start =
            header_end.checked_next_multiple_of(alignment).or_fail(GGUF_SHARD_INVALID, || format!("no data section starts at a multiple of {alignment}"))?;
        for record in records {
            if record.dims().is_empty() {
                return Err(AppError::new(GGUF_SHARD_INVALID, format!("tensor {} has no dimension", record.name())));
            }
            let name = record.name().to_owned();
            let tensor = record.place(shard, data_start).or_fail(GGUF_SHARD_INVALID, || format!("tensor {name} runs past the end of the file"))?;
            match tensors.entry(name) {
                Entry::Vacant(slot) => {
                    slot.insert(tensor);
                }
                Entry::Occupied(slot) => return Err(AppError::new(GGUF_SHARD_INVALID, format!("tensor {} appears twice", slot.key()))),
            }
        }
        Ok(())
    }
}

impl GgufServiceInterface for GgufService {
    fn open(&self, folder: &FilePath) -> Result<GgufModel, AppError> {
        let paths: Vec<FilePath> = self.files.list_sorted(folder)?.into_iter().filter(|path| path.has_extension("gguf")).collect();
        if paths.is_empty() {
            return Err(AppError::new(GGUF_SHARD_MISSING, format!("no .gguf file in {folder}")));
        }
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(paths.len());
        for (shard, path) in paths.into_iter().enumerate() {
            let region = self.mmap.open(&path)?;
            self.read_shard(shard, region.bytes(), &mut metadata, &mut tensors).or_fail(GGUF_SHARD_INVALID, || format!("invalid GGUF file {path}"))?;
            shards.push(GgufShard::new(path, region));
        }
        if let Some(expected) = metadata.get("split.tensors.count").and_then(GgufValue::as_u64)
            && expected as usize != tensors.len()
        {
            return Err(AppError::new(GGUF_SHARD_INVALID, format!("the shards hold {} tensors, the split declares {expected}", tensors.len())));
        }
        Ok(GgufModel::new(shards, metadata, tensors))
    }

    fn meta_u64(&self, model: &GgufModel, key: &str) -> Result<u64, AppError> {
        model.key_values().get(key).and_then(GgufValue::as_u64).or_fail(GGUF_KEY_MISSING, || format!("missing integer metadata {key}"))
    }

    fn meta_f64(&self, model: &GgufModel, key: &str) -> Result<f64, AppError> {
        model.key_values().get(key).and_then(GgufValue::as_f64).or_fail(GGUF_KEY_MISSING, || format!("missing number metadata {key}"))
    }

    fn meta_str(&self, model: &GgufModel, key: &str) -> Result<String, AppError> {
        let value = model.key_values().get(key).and_then(GgufValue::as_str).or_fail(GGUF_KEY_MISSING, || format!("missing string metadata {key}"))?;
        Ok(value.to_owned())
    }

    fn meta_u64_array(&self, model: &GgufModel, key: &str) -> Result<Vec<u64>, AppError> {
        let values = model.key_values().get(key).and_then(GgufValue::as_array).or_fail(GGUF_KEY_MISSING, || format!("missing array metadata {key}"))?;
        values.iter().map(|value| value.as_u64().or_fail(GGUF_KEY_MISSING, || format!("{key} holds a non-integer"))).collect()
    }
}
