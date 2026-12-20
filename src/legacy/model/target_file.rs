//! The target's GGUF shards as V1's code reads them, over the `target_file` service: the diagnostics read any
//! tensor and any key, the engine and the draft go through the service's port.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;

use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::model::model_types::TensorRef;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};

/// A model read from its GGUF shards.
pub struct Gguf {
    file: TargetFileService,
}

impl Gguf {
    /// Opens every `*.gguf` shard of `dir`, in name order.
    pub fn open_dir(shim: &LegacyShim, dir: &Path) -> Result<Self> {
        Ok(Self { file: shim.target_file(dir).legacy()? })
    }

    /// The service's port, for the engine and the draft.
    pub fn target_file(&self) -> &dyn TargetFileServiceInterface {
        &self.file
    }

    pub fn meta_iter(&self) -> impl Iterator<Item = (&String, &GgufValue)> {
        self.file.model().key_values().iter()
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorRef> {
        self.file.tensor(name).legacy()
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorRef> {
        self.file.every_tensor()
    }

    /// The stored bytes of a tensor.
    pub fn bytes(&self, info: &TensorRef) -> Result<&[u8]> {
        self.file.bytes(info).legacy()
    }

    /// The stored bytes of `count` rows starting at `first`.
    pub fn row_bytes(&self, info: &TensorRef, first: usize, count: usize) -> Result<&[u8]> {
        self.file.rows_bytes(info, first, count).legacy()
    }
    pub fn file(&self) -> &TargetFileService {
        &self.file
    }
}
