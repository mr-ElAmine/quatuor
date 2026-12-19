//! The target's GGUF shards as V1's code reads them. The gguf tool maps and reads the files; this view adds the
//! GGML type of each tensor, which stays in `formats::quant` until the `target_file` service takes it over.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};

use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::model::model_gguf_types::{GgufModel, GgufTensor, GgufValue};
use crate::legacy::formats::quant::GgmlType;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};

/// Where a tensor lives and how it is stored.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: `dims[0]` is the contiguous dimension (the row length of a matrix).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    shard: usize,
    offset: u64,
    nbytes: u64,
}

impl TensorInfo {
    /// The typed view of a tensor of a shard of `file_len` bytes, with V1's checks of its type and its extent.
    fn typed(tensor: &GgufTensor, file_len: usize) -> Result<Self> {
        let name = tensor.name();
        let ty = GgmlType::from_id(tensor.type_id()).with_context(|| format!("tensor {name}"))?;
        let dims = tensor.dims().to_vec();
        let rows: u64 = dims[1..].iter().product();
        let nbytes = rows * ty.row_bytes(dims[0] as usize) as u64;
        ensure!(tensor.offset() + nbytes <= file_len as u64, "tensor {name} runs past the end of the file");
        Ok(Self { name: name.to_owned(), dims, ty, shard: tensor.shard(), offset: tensor.offset(), nbytes })
    }

    /// Number of elements of one row (`dims[0]`).
    pub fn row_len(&self) -> usize {
        self.dims[0] as usize
    }

    /// Number of rows (the product of every dimension but the first).
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product::<u64>() as usize
    }

    /// Stored bytes of one row.
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.row_len())
    }

    pub fn nbytes(&self) -> u64 {
        self.nbytes
    }
}

/// A model read from its GGUF shards.
pub struct Gguf {
    service: Arc<dyn GgufServiceInterface>,
    model: GgufModel,
    tensors: BTreeMap<String, TensorInfo>,
}

impl Gguf {
    /// Opens every `*.gguf` shard of `dir`, in name order.
    pub fn open_dir(shim: &LegacyShim, dir: &Path) -> Result<Self> {
        let service = shim.gguf();
        let model = service.open(&FilePath::new(dir.to_path_buf())).legacy()?;
        let mut tensors = BTreeMap::new();
        for tensor in model.tensors().values() {
            let shard = &model.shards()[tensor.shard()];
            let info = TensorInfo::typed(tensor, shard.bytes().len()).with_context(|| format!("invalid GGUF file {}", shard.path()))?;
            tensors.insert(info.name.clone(), info);
        }
        Ok(Self { service, model, tensors })
    }

    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.model.key_values().get(key)
    }

    pub fn meta_iter(&self) -> impl Iterator<Item = (&String, &GgufValue)> {
        self.model.key_values().iter()
    }

    pub fn meta_u64(&self, key: &str) -> Result<u64> {
        self.service.meta_u64(&self.model, key).legacy()
    }

    pub fn meta_f64(&self, key: &str) -> Result<f64> {
        self.service.meta_f64(&self.model, key).legacy()
    }

    pub fn meta_str(&self, key: &str) -> Result<String> {
        self.service.meta_str(&self.model, key).legacy()
    }

    pub fn meta_u64_array(&self, key: &str) -> Result<Vec<u64>> {
        self.service.meta_u64_array(&self.model, key).legacy()
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo> {
        self.tensors.values()
    }

    /// The stored bytes of a tensor.
    pub fn bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = info.offset as usize;
        &self.model.shards()[info.shard].bytes()[start..start + info.nbytes as usize]
    }

    /// The stored bytes of `count` rows starting at `first`.
    pub fn row_bytes(&self, info: &TensorInfo, first: usize, count: usize) -> &[u8] {
        let row = info.row_bytes();
        &self.bytes(info)[first * row..(first + count) * row]
    }

    /// Asks the system to start reading `count` rows from `first` into memory without
    /// waiting, so that the reads of many scattered rows overlap.
    pub fn prefetch_rows(&self, info: &TensorInfo, first: usize, count: usize) {
        let row = info.row_bytes();
        let start = info.offset as usize + first * row;
        // A refused advice only loses the overlap.
        drop(self.model.shards()[info.shard].will_need(start..start + count * row));
    }
}
