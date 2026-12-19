//! Read-only access to a GGUF model made of one or more shards.
//!
//! The files are memory-mapped and never written. A tensor is exposed as a byte slice
//! in its stored quantization; `formats::quant` turns rows into `f32`.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use memmap2::{Advice, Mmap};

use super::quant::GgmlType;

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

/// A metadata value of the GGUF key/value section.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U64(v) => Some(v),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F64(v) => Some(v),
            Value::U64(v) => Some(v as f64),
            Value::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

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
    meta: BTreeMap<String, Value>,
    tensors: BTreeMap<String, TensorInfo>,
    shards: Vec<Mmap>,
}

impl Gguf {
    /// Opens every `*.gguf` shard of `dir`, in name order.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("cannot list {}", dir.display()))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "gguf"))
            .collect();
        paths.sort();
        ensure!(!paths.is_empty(), "no .gguf file in {}", dir.display());
        Self::open(&paths)
    }

    /// Opens the given shards. Metadata of later shards does not replace earlier keys.
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        let mut meta = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(paths.len());
        for (shard, path) in paths.iter().enumerate() {
            let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
            // SAFETY: the mapping is read-only and private; the model files are never modified by this program.
            let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("cannot map {}", path.display()))?;
            parse_shard(&mmap, shard, &mut meta, &mut tensors).with_context(|| format!("invalid GGUF file {}", path.display()))?;
            shards.push(mmap);
        }
        if let Some(expected) = meta.get("split.tensors.count").and_then(Value::as_u64) {
            ensure!(expected as usize == tensors.len(), "the shards hold {} tensors, the split declares {expected}", tensors.len());
        }
        Ok(Self { meta, tensors, shards })
    }

    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }

    pub fn meta_iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.meta.iter()
    }

    pub fn meta_u64(&self, key: &str) -> Result<u64> {
        self.meta(key).and_then(Value::as_u64).with_context(|| format!("missing integer metadata {key}"))
    }

    pub fn meta_f64(&self, key: &str) -> Result<f64> {
        self.meta(key).and_then(Value::as_f64).with_context(|| format!("missing number metadata {key}"))
    }

    pub fn meta_str(&self, key: &str) -> Result<&str> {
        self.meta(key).and_then(Value::as_str).with_context(|| format!("missing string metadata {key}"))
    }

    pub fn meta_u64_array(&self, key: &str) -> Result<Vec<u64>> {
        let values = self.meta(key).and_then(Value::as_array).with_context(|| format!("missing array metadata {key}"))?;
        values.iter().map(|v| v.as_u64().with_context(|| format!("{key} holds a non-integer"))).collect()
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
        &self.shards[info.shard][start..start + info.nbytes as usize]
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
        // A refused advice only loses the overlap.
        let _ = self.shards[info.shard].advise_range(Advice::WillNeed, info.offset as usize + first * row, count * row);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.data.len(), "unexpected end of file");
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U64(u64::from(self.take(1)?[0])),
            1 => Value::I64(i64::from(self.take(1)?[0] as i8)),
            2 => Value::U64(u64::from(u16::from_le_bytes(self.take(2)?.try_into()?))),
            3 => Value::I64(i64::from(i16::from_le_bytes(self.take(2)?.try_into()?))),
            4 => Value::U64(u64::from(self.u32()?)),
            5 => Value::I64(i64::from(self.u32()? as i32)),
            6 => Value::F64(f64::from(f32::from_le_bytes(self.take(4)?.try_into()?))),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let element = self.u32()?;
                let len = self.u64()? as usize;
                let mut values = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    values.push(self.value(element)?);
                }
                Value::Array(values)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into()?)),
            other => bail!("unknown metadata type {other}"),
        })
    }
}

fn parse_shard(data: &[u8], shard: usize, meta: &mut BTreeMap<String, Value>, tensors: &mut BTreeMap<String, TensorInfo>) -> Result<()> {
    let mut reader = Reader { data, pos: 0 };
    ensure!(reader.take(4)? == MAGIC, "not a GGUF file");
    let version = reader.u32()?;
    ensure!(version == 3, "unsupported GGUF version {version}");
    let tensor_count = reader.u64()? as usize;
    let kv_count = reader.u64()? as usize;

    for _ in 0..kv_count {
        let key = reader.string()?;
        let ty = reader.u32()?;
        let value = reader.value(ty)?;
        meta.entry(key).or_insert(value);
    }

    struct Pending {
        name: String,
        dims: Vec<u64>,
        ty: GgmlType,
        relative: u64,
    }
    let mut pending = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let n_dims = reader.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(reader.u64()?);
        }
        let ty = GgmlType::from_id(reader.u32()?).with_context(|| format!("tensor {name}"))?;
        let relative = reader.u64()?;
        pending.push(Pending { name, dims, ty, relative });
    }

    let alignment = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(DEFAULT_ALIGNMENT);
    let data_start = (reader.pos as u64).div_ceil(alignment) * alignment;
    for p in pending {
        ensure!(!p.dims.is_empty(), "tensor {} has no dimension", p.name);
        let rows: u64 = p.dims[1..].iter().product();
        let nbytes = rows * p.ty.row_bytes(p.dims[0] as usize) as u64;
        let offset = data_start + p.relative;
        ensure!(offset + nbytes <= data.len() as u64, "tensor {} runs past the end of the file", p.name);
        let info = TensorInfo { name: p.name.clone(), dims: p.dims, ty: p.ty, shard, offset, nbytes };
        ensure!(tensors.insert(p.name.clone(), info).is_none(), "tensor {} appears twice", p.name);
    }
    Ok(())
}
