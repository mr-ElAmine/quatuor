use std::collections::BTreeMap;
use std::ops::Range;

use crate::domain::interface::services::mmap_service_interface::MappedRegionServiceInterface;

/// One tensor of a safetensors file: its element type as the file names it, its row-major shape (a linear weight
/// is `[out, in]`) and its bytes in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorFileTensor {
    dtype: String,
    shape: Vec<usize>,
    range: Range<usize>,
}

impl TensorFileTensor {
    pub fn new(dtype: String, shape: Vec<usize>, range: Range<usize>) -> Self {
        Self { dtype, shape, range }
    }

    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The bytes of the tensor in its file.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

/// The header of a safetensors file: its tensors in name order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorFileLayout {
    tensors: BTreeMap<String, TensorFileTensor>,
}

impl TensorFileLayout {
    pub fn new(tensors: BTreeMap<String, TensorFileTensor>) -> Self {
        Self { tensors }
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorFileTensor> {
        &self.tensors
    }
}

/// A mapped safetensors file and its tensors in name order.
pub struct TensorFile {
    region: Box<dyn MappedRegionServiceInterface>,
    layout: TensorFileLayout,
}

impl TensorFile {
    pub fn new(region: Box<dyn MappedRegionServiceInterface>, layout: TensorFileLayout) -> Self {
        Self { region, layout }
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorFileTensor> {
        self.layout.tensors()
    }

    /// The stored bytes of `range` of this file, the range of one of its tensors; nothing for a range past its end.
    pub fn bytes(&self, range: Range<usize>) -> &[u8] {
        self.region.bytes().get(range).unwrap_or_default()
    }
}
