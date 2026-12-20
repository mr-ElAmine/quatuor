//! The model's weights on the GPU, by name, over the weights service (`src/application/services/model/weights/`).
//! The QSA indexer and the MTP block are not loaded: dense attention needs no indexer up to its token budget, and
//! DFlash2 drafts.

use std::collections::HashMap;

use anyhow::{Context, Result};

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::model::weights::weights_types::{WeightHandle, WeightSource};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::legacy_shim::LegacyResult;

/// A matrix of the codes arena: one matrix, or `experts` matrices of `out_dim` rows each.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    /// The format's name in the kernel names.
    pub kernel: &'static str,
    pub in_dim: usize,
    pub out_dim: usize,
    /// `out_dim` padded to a multiple of 32.
    pub out_pad: usize,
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

impl<A: GpuInfrastructureInterface> Weights<A> {
    /// Puts `sources`, named `names`, on the GPU through the weights service, and keeps their handles by name.
    pub fn load(
        service: &WeightsService,
        gpu: &GpuService<A>,
        settled: &GpuSettled,
        names: &[&str],
        sources: &[WeightSource<'_>],
        progress: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let (codes, meta, vectors, handles) = service.load(gpu, settled, sources, progress).legacy()?.into_parts();
        let mut matrices = HashMap::new();
        let mut vectors_at = HashMap::new();
        for (&name, handle) in names.iter().zip(handles) {
            match handle {
                WeightHandle::Matrix(m) => {
                    let matrix = Matrix {
                        kernel: m.kernel(),
                        in_dim: m.columns(),
                        out_dim: m.rows(),
                        out_pad: m.padded_rows(),
                        codes: m.codes_offset(),
                        meta: m.scales_offset(),
                        words: m.words(),
                        scales: m.scales(),
                    };
                    matrices.insert(name.to_owned(), matrix);
                }
                WeightHandle::Vector { offset, count } => {
                    vectors_at.insert(name.to_owned(), (offset, count));
                }
            }
        }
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
