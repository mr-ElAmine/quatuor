use std::collections::BTreeMap;
use std::ops::Range;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::mmap_service_interface::MappedRegionServiceInterface;

/// A metadata value of a GGUF file: every integer reads as `U64` or `I64`, every float as `F64`.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// An unsigned value, or a signed one that is not negative.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(value) => Some(value),
            Self::I64(value) => u64::try_from(value).ok(),
            Self::F64(_) | Self::Bool(_) | Self::Str(_) | Self::Array(_) => None,
        }
    }

    /// A float, or an integer as a float.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(value) => Some(value),
            Self::U64(value) => Some(value as f64),
            Self::I64(value) => Some(value as f64),
            Self::Bool(_) | Self::Str(_) | Self::Array(_) => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(value) => Some(value),
            Self::U64(_) | Self::I64(_) | Self::F64(_) | Self::Bool(_) | Self::Array(_) => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(values) => Some(values),
            Self::U64(_) | Self::I64(_) | Self::F64(_) | Self::Bool(_) | Self::Str(_) => None,
        }
    }
}

/// One tensor record of a GGUF shard as the file writes it; its offset counts from the shard's data section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorRecord {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    offset: u64,
}

impl GgufTensorRecord {
    pub fn new(name: String, dims: Vec<u64>, type_id: u32, offset: u64) -> Self {
        Self { name, dims, type_id, offset }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// GGUF order: `dims[0]` is the contiguous dimension, the row length of a matrix.
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// The tensor of shard `shard`, whose data section starts at byte `data_start`; `None` past `u64`.
    pub fn place(self, shard: usize, data_start: u64) -> Option<GgufTensor> {
        let offset = data_start.checked_add(self.offset)?;
        Some(GgufTensor { name: self.name, dims: self.dims, type_id: self.type_id, shard, offset })
    }
}

/// What one GGUF shard declares before its data: the metadata (a repeated key keeps its first value), the tensor
/// records in file order, and the byte where its header ends.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufLayout {
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<GgufTensorRecord>,
    header_end: u64,
}

impl GgufLayout {
    pub fn new(metadata: BTreeMap<String, GgufValue>, tensors: Vec<GgufTensorRecord>, header_end: u64) -> Self {
        Self { metadata, tensors, header_end }
    }

    pub fn into_parts(self) -> (BTreeMap<String, GgufValue>, Vec<GgufTensorRecord>, u64) {
        (self.metadata, self.tensors, self.header_end)
    }
}

/// A tensor of a GGUF model: what its file says of it, its shard and its first byte in that shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    shard: usize,
    offset: u64,
}

impl GgufTensor {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// GGUF order: `dims[0]` is the contiguous dimension, the row length of a matrix.
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// The GGML type number of the stored elements.
    pub fn type_id(&self) -> u32 {
        self.type_id
    }

    pub fn shard(&self) -> usize {
        self.shard
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }
}

/// One mapped shard of a GGUF model.
pub struct GgufShard {
    path: FilePath,
    region: Box<dyn MappedRegionServiceInterface>,
}

impl GgufShard {
    pub fn new(path: FilePath, region: Box<dyn MappedRegionServiceInterface>) -> Self {
        Self { path, region }
    }

    pub fn path(&self) -> &FilePath {
        &self.path
    }

    pub fn bytes(&self) -> &[u8] {
        self.region.bytes()
    }

    /// Asks the system to start reading `range` without waiting.
    pub fn will_need(&self, range: Range<usize>) -> Result<(), AppError> {
        self.region.will_need(range)
    }
}

/// A GGUF model: its mapped shards in name order, its metadata and its tensors, both in name order.
pub struct GgufModel {
    shards: Vec<GgufShard>,
    metadata: BTreeMap<String, GgufValue>,
    tensors: BTreeMap<String, GgufTensor>,
}

impl GgufModel {
    pub fn new(shards: Vec<GgufShard>, metadata: BTreeMap<String, GgufValue>, tensors: BTreeMap<String, GgufTensor>) -> Self {
        Self { shards, metadata, tensors }
    }

    pub fn shards(&self) -> &[GgufShard] {
        &self.shards
    }

    pub fn key_values(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, GgufTensor> {
        &self.tensors
    }
}
