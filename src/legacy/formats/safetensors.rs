//! Read-only access to a safetensors file (the DFlash2 draft weights).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Shape and byte range of one tensor.
#[derive(Debug, Clone)]
pub struct TensorView {
    /// Row-major shape, as PyTorch stores it: a linear weight is `[out, in]`.
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A memory-mapped safetensors file whose tensors are all bfloat16.
pub struct Safetensors {
    mmap: Mmap,
    tensors: BTreeMap<String, TensorView>,
}

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // SAFETY: the mapping is read-only and private; the file is never modified by this program.
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("cannot map {}", path.display()))?;
        ensure!(mmap.len() >= 8, "file too short");
        let header_len = u64::from_le_bytes(mmap[..8].try_into()?) as usize;
        ensure!(8 + header_len <= mmap.len(), "header runs past the end of the file");
        let header: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..8 + header_len]).context("invalid safetensors header")?;
        let data_start = 8 + header_len;
        let mut tensors = BTreeMap::new();
        for (name, value) in header {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawTensor = serde_json::from_value(value).with_context(|| format!("tensor {name}"))?;
            ensure!(raw.dtype == "BF16", "tensor {name} is {}, expected BF16", raw.dtype);
            let (start, end) = (data_start + raw.data_offsets[0], data_start + raw.data_offsets[1]);
            ensure!(end <= mmap.len() && start <= end, "tensor {name} runs past the end of the file");
            ensure!(end - start == 2 * raw.shape.iter().product::<usize>(), "tensor {name} has a wrong byte count");
            tensors.insert(name, TensorView { shape: raw.shape, start, end });
        }
        Ok(Self { mmap, tensors })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorView> {
        self.tensors.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// The stored bfloat16 bytes of a tensor.
    pub fn bytes(&self, view: &TensorView) -> &[u8] {
        &self.mmap[view.start..view.end]
    }
}
