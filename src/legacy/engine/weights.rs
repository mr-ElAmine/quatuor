//! The model's weights on the GPU. Every matrix of the trunk and of the head is re-laid in
//! the column layout (`src/domain/quant/quant_column_types.rs`) inside one arena; every vector is converted to
//! f32 inside another. The token embeddings and the PLE table stay in the GGUF mapping,
//! where the CPU reads the few rows a cycle needs. The QSA indexer and the MTP block are
//! not loaded: dense attention needs no indexer up to its token budget, and DFlash2 drafts.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

use anyhow::{Context, Result};

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_types::{RowSelection, TensorRef};
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::legacy_shim::LegacyResult;

/// Byte alignment of every matrix and vector inside its arena.
const ALIGN: usize = 256;

/// A matrix of the codes arena: one matrix, or `experts` matrices of `out_dim` rows each.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    /// The format's name in the kernel names.
    pub kernel: &'static str,
    pub in_dim: usize,
    pub out_dim: usize,
    /// `out_dim` padded to a multiple of 32.
    pub out_pad: usize,
    pub experts: usize,
    /// Byte offset of the code words in the codes arena.
    pub codes: usize,
    /// Byte offset of the scale plane in the meta arena; 0 for a format without one.
    pub meta: usize,
    /// Code words of one expert (of the whole matrix when it has no experts).
    pub words: usize,
    /// 16-bit scales of one expert.
    pub scales: usize,
}

pub struct Weights<A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    pub codes: A::Buffer,
    pub meta: A::Buffer,
    pub vectors: A::Buffer,
    matrices: HashMap<String, Matrix>,
    /// Byte offset and length in floats of each vector.
    vectors_at: HashMap<String, (usize, usize)>,
}

/// A tensor to put on the GPU.
pub struct Source<'a> {
    pub name: String,
    pub ty: GgmlType,
    /// GGUF order: the row length first.
    pub dims: Vec<usize>,
    /// Re-laid as a matrix (or a stack of expert matrices); else converted to f32.
    pub matrix: bool,
    pub origin: Origin<'a>,
}

/// Where the bytes of a source come from: a tensor of the target, the listed rows of one (the draft's head), or a
/// tensor of the draft.
#[derive(Clone, Copy)]
pub enum Origin<'a> {
    Target(&'a dyn TargetFileServiceInterface, &'a TensorRef, Option<&'a [u32]>),
    Draft(&'a dyn DraftFileServiceInterface, &'a TensorRef),
}

impl Origin<'_> {
    /// Re-lays expert `expert` of the source (its only matrix when it has no experts) into `codes` and `scales`.
    fn repack(self, expert: usize, codes: &mut [u32], scales: &mut [u16]) -> Result<()> {
        match self {
            Self::Target(file, tensor, Some(rows)) => file.repack(tensor, RowSelection::Rows(rows), codes, scales),
            Self::Target(file, tensor, None) if tensor.dims().len() == 3 => file.repack(tensor, RowSelection::Expert(expert), codes, scales),
            Self::Target(file, tensor, None) => file.repack(tensor, RowSelection::All, codes, scales),
            Self::Draft(file, tensor) => file.repack(tensor, codes, scales),
        }
        .legacy()
    }

    /// Converts the source, a vector, to f32 into `out`.
    fn dequantize(self, out: &mut [f32]) -> Result<()> {
        match self {
            Self::Target(file, tensor, _) => file.dequantize(tensor, out).legacy(),
            Self::Draft(file, tensor) => {
                tensor.format().dequantize(file.bytes(tensor), out);
                Ok(())
            }
        }
    }
}

impl<A: GpuInfrastructureInterface> Weights<A> {
    /// Loads the weights of the trunk layers and of the head, re-laying the
    /// matrices on all cores. `progress` gets the matrices done and their total.
    pub fn load(gpu: &GpuService<A>, settled: &GpuSettled, target_file: &dyn TargetFileServiceInterface, progress: impl FnMut(usize, usize)) -> Result<Self> {
        let sources: Vec<Source<'_>> = target_file
            .tensors()
            .iter()
            .map(|tensor| Source {
                name: tensor.name().to_owned(),
                ty: tensor.format(),
                dims: tensor.dims().to_vec(),
                matrix: tensor.is_matrix(),
                origin: Origin::Target(target_file, tensor, None),
            })
            .collect();
        Self::from_sources(gpu, settled, &sources, progress)
    }

    /// Puts `sources` on the GPU, re-laying the matrices on all cores.
    pub fn from_sources(gpu: &GpuService<A>, settled: &GpuSettled, sources: &[Source<'_>], mut progress: impl FnMut(usize, usize)) -> Result<Self> {
        let mut matrices = HashMap::new();
        let mut jobs: Vec<(&Source<'_>, Matrix)> = Vec::new();
        let mut vectors_at = HashMap::new();
        let mut vector_jobs = Vec::new();
        let (mut codes_end, mut meta_end, mut vectors_end) = (0usize, 0usize, 0usize);
        for info in sources {
            if info.matrix {
                let layout = ColumnMatrix::of(info.ty).with_context(|| format!("no column layout for {}", info.ty.name()))?;
                let (block_words, scaled) = (layout.words(), layout.scaled());
                let experts = if info.dims.len() == 3 { info.dims[2] } else { 1 };
                let in_dim = info.dims[0];
                let out_dim = info.dims[1..].iter().product::<usize>() / experts;
                let out_pad = out_dim.next_multiple_of(32);
                let blocks = in_dim / 256;
                let words = out_pad * blocks * block_words;
                let scales = if scaled { out_pad * blocks } else { 0 };
                let kernel = info.ty.kernel_name().context("a column format has a kernel name")?;
                let m = Matrix { kernel, in_dim, out_dim, out_pad, experts, codes: codes_end, meta: if scaled { meta_end } else { 0 }, words, scales };
                codes_end += (words * experts * 4).next_multiple_of(ALIGN);
                meta_end += (scales * experts * 2).next_multiple_of(ALIGN);
                matrices.insert(info.name.clone(), m);
                jobs.push((info, m));
            } else {
                let count: usize = info.dims.iter().product();
                vectors_at.insert(info.name.clone(), (vectors_end, count));
                vector_jobs.push((info, vectors_end, count));
                vectors_end += (count * 4).next_multiple_of(ALIGN);
            }
        }
        let mut codes = gpu.buffer(codes_end.max(ALIGN)).legacy()?;
        let mut meta = gpu.buffer(meta_end.max(ALIGN)).legacy()?;
        let mut vectors = gpu.buffer(vectors_end.max(ALIGN)).legacy()?;
        {
            let out = gpu.write::<f32>(&mut vectors, settled);
            for &(info, at, count) in &vector_jobs {
                info.origin.dequantize(&mut out[at / 4..at / 4 + count])?;
            }
        }

        let total: usize = jobs.iter().map(|(_, m)| m.experts).sum();
        let next = AtomicUsize::new(0);
        let workers = thread::available_parallelism().map(usize::from).unwrap_or(4);
        thread::scope(|s| -> Result<()> {
            let (tx, rx) = mpsc::sync_channel::<Result<(usize, usize, Vec<u32>, Vec<u16>)>>(2 * workers);
            for _ in 0..workers {
                let (tx, jobs, next) = (tx.clone(), &jobs, &next);
                s.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(info, m)) = jobs.get(i) else { return };
                        for e in 0..m.experts {
                            let (mut codes, mut scales) = (vec![0u32; m.words], vec![0u16; m.scales]);
                            let laid = info.origin.repack(e, &mut codes, &mut scales);
                            if tx.send(laid.map(|()| (i, e, codes, scales))).is_err() {
                                return;
                            }
                        }
                    }
                });
            }
            drop(tx);
            let codes_out = gpu.write::<u32>(&mut codes, settled);
            let meta_out = gpu.write::<u16>(&mut meta, settled);
            let mut done = 0;
            for message in rx {
                let (i, e, laid_codes, laid_scales) = message?;
                let m = jobs[i].1;
                let at = m.codes / 4 + e * m.words;
                codes_out[at..at + m.words].copy_from_slice(&laid_codes);
                if m.scales > 0 {
                    let at = m.meta / 2 + e * m.scales;
                    meta_out[at..at + m.scales].copy_from_slice(&laid_scales);
                }
                done += 1;
                if done % 512 == 0 || done == total {
                    progress(done, total);
                }
            }
            Ok(())
        })?;
        Ok(Self { codes, meta, vectors, matrices, vectors_at })
    }

    pub fn matrix(&self, name: &str) -> Result<Matrix> {
        self.matrices.get(name).copied().with_context(|| format!("no matrix {name} on the GPU"))
    }

    /// Byte offset of the vector `name` in the vectors arena.
    pub fn vector(&self, name: &str) -> Result<usize> {
        self.vectors_at.get(name).map(|&(at, _)| at).with_context(|| format!("no vector {name} on the GPU"))
    }

    pub fn bytes(&self, gpu: &GpuService<A>) -> usize {
        gpu.buffer_length(&self.codes) + gpu.buffer_length(&self.meta) + gpu.buffer_length(&self.vectors)
    }
}
