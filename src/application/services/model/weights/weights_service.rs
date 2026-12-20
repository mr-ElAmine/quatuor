use std::sync::Arc;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;
use crate::application::services::model::weights::weights_error_code::WEIGHTS_SHAPE_INVALID;
use crate::application::services::model::weights::weights_error_code::WEIGHTS_TENSOR_MISSING;
use crate::application::services::model::weights::weights_error_code::WEIGHTS_TYPE_UNSUPPORTED;
use crate::application::services::model::weights::weights_types::WeightArenas;
use crate::application::services::model::weights::weights_types::WeightHandle;
use crate::application::services::model::weights::weights_types::WeightJob;
use crate::application::services::model::weights::weights_types::WeightLayout;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::application::services::model::weights::weights_types::WeightSource;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::quant::quant_column_types::ColumnMatrix;

/// The model's weights on the GPU. Every matrix is re-laid in the column layout inside the codes arena, its 16-bit
/// scales inside the scales arena; every vector is converted to f32 inside the vectors arena. The token embeddings and
/// the PLE table stay in the file's mapping, where the CPU reads the few rows a cycle needs.
pub struct WeightsService {
    parallel: Arc<dyn ParallelServiceInterface>,
}

impl WeightsService {
    /// Byte alignment of every matrix and vector inside its arena (V1 `src/engine/weights.rs:20`).
    const ALIGN: usize = 256;

    pub fn new(parallel: Arc<dyn ParallelServiceInterface>) -> Self {
        Self { parallel }
    }

    /// The sources of the target's weights: the tensors the engine loads, in name order.
    pub fn target_sources(target: &dyn TargetFileServiceInterface) -> Vec<WeightSource<'_>> {
        target.tensors().iter().map(|tensor| WeightSource::Target(target, tensor)).collect()
    }

    /// The sources of the draft's weights: its tensors in name order without the selector's codebooks, which stay on
    /// the CPU, then its head, the rows `head` of the target's output matrix (V1 `src/engine/draft.rs:195-235`).
    pub fn draft_sources<'a>(
        draft: &'a dyn DraftFileServiceInterface,
        target: &'a dyn TargetFileServiceInterface,
        head: &'a [u32],
    ) -> Result<Vec<WeightSource<'a>>, AppError> {
        let name = TensorName::render_top("output");
        let output = target.tensors().iter().find(|tensor| tensor.name() == name).or_fail(WEIGHTS_TENSOR_MISSING, || format!("missing tensor {name}"))?;
        let mut sources: Vec<WeightSource<'a>> =
            draft.tensors().iter().filter(|tensor| !tensor.name().contains("codebook")).map(|tensor| WeightSource::Draft(draft, tensor)).collect();
        sources.push(WeightSource::TargetRows(target, output, head));
        Ok(sources)
    }

    /// Places `sources` in their order, as V1 did: a matrix takes the next free bytes of the codes arena and, when its
    /// format has a scale plane, of the scales arena; a vector takes the next free bytes of the vectors arena. Every
    /// place starts at a multiple of `ALIGN`, and every arena holds at least `ALIGN` bytes.
    pub fn layout(sources: &[WeightSource<'_>]) -> Result<WeightLayout, AppError> {
        let mut handles = Vec::with_capacity(sources.len());
        let (mut codes, mut scales, mut vectors) = (0_usize, 0_usize, 0_usize);
        for &source in sources {
            if !source.is_matrix() {
                let count = source.count();
                handles.push(WeightHandle::Vector { offset: vectors, count });
                vectors += (count * 4).next_multiple_of(Self::ALIGN);
                continue;
            }
            let format = source.tensor().format();
            let column = ColumnMatrix::of(format).or_fail(WEIGHTS_TYPE_UNSUPPORTED, || format!("no column layout for {}", format.name()))?;
            let kernel = format.kernel_name().or_fail(WEIGHTS_TYPE_UNSUPPORTED, || "a column format has a kernel name".to_owned())?;
            let (columns, rows, experts) = source.shape()?;
            let (words, plane) = column.planes(rows, columns);
            let scales_offset = if column.scaled() { scales } else { 0 };
            handles.push(WeightHandle::Matrix(WeightMatrix::new(kernel, columns, rows, experts, codes, scales_offset, words, plane)));
            codes += (words * experts * 4).next_multiple_of(Self::ALIGN);
            scales += (plane * experts * 2).next_multiple_of(Self::ALIGN);
        }
        Ok(WeightLayout::new(handles, codes.max(Self::ALIGN), scales.max(Self::ALIGN), vectors.max(Self::ALIGN)))
    }

    /// Cuts the codes and scales arenas along `layout`: one pair of slices per matrix and expert, in the layout's order.
    /// No two pairs share a value, and a format without a scale plane gets an empty scales slice.
    pub fn split<'v>(layout: &WeightLayout, codes: &'v mut [u32], scales: &'v mut [u16]) -> Result<Vec<WeightJob<'v>>, AppError> {
        let (codes_places, scales_places): (Vec<_>, Vec<_>) = layout
            .handles()
            .iter()
            .filter_map(|handle| match handle {
                WeightHandle::Matrix(matrix) => Some(matrix),
                WeightHandle::Vector { .. } => None,
            })
            .flat_map(|matrix| {
                let (words, plane) = (matrix.words(), matrix.scales());
                (0..matrix.experts())
                    .map(move |expert| ((matrix.codes_offset() / 4 + expert * words, words), (matrix.scales_offset() / 2 + expert * plane, plane)))
            })
            .unzip();
        let jobs = Self::cut(codes, &codes_places).zip(Self::cut(scales, &scales_places));
        let (codes, scales) = jobs.or_fail(WEIGHTS_SHAPE_INVALID, || "a matrix runs past the end of its arena".to_owned())?;
        Ok(codes.into_iter().zip(scales).collect())
    }

    /// Puts `sources` on the GPU: lays them out, allocates the three arenas, converts the vectors on the calling thread,
    /// then re-lays the matrices on every core, one job per matrix and expert, each straight into its slices of the
    /// arenas. `progress` gets V1's line `\rweights {done}/{total}`, every 512 jobs and at the end.
    pub fn load<A: GpuInfrastructureInterface>(
        &self,
        gpu: &GpuService<A>,
        settled: &GpuSettled,
        sources: &[WeightSource<'_>],
        progress: &mut dyn FnMut(&str),
    ) -> Result<WeightArenas<A>, AppError> {
        let layout = Self::layout(sources)?;
        let (codes_length, scales_length, vectors_length) = layout.lengths();
        let mut codes = gpu.buffer(codes_length)?;
        let mut scales = gpu.buffer(scales_length)?;
        let mut vectors = gpu.buffer(vectors_length)?;
        let out = gpu.write::<f32>(&mut vectors, settled);
        for (source, handle) in sources.iter().zip(layout.handles()) {
            if let WeightHandle::Vector { offset, count } = *handle {
                let at = offset / 4;
                let values = out.get_mut(at..at + count).or_fail(WEIGHTS_SHAPE_INVALID, || "a vector runs past the end of its arena".to_owned())?;
                source.dequantize(values)?;
            }
        }
        let owners: Vec<(&WeightSource<'_>, usize)> = sources
            .iter()
            .zip(layout.handles())
            .flat_map(|(source, handle)| {
                let experts = match handle {
                    WeightHandle::Matrix(matrix) => matrix.experts(),
                    WeightHandle::Vector { .. } => 0,
                };
                (0..experts).map(move |expert| (source, expert))
            })
            .collect();
        let jobs = Self::split(&layout, gpu.write::<u32>(&mut codes, settled), gpu.write::<u16>(&mut scales, settled))?;
        let work = |number: usize, job_codes: &mut [u32], job_scales: &mut [u16]| {
            let &(source, expert) = owners.get(number).or_fail(WEIGHTS_SHAPE_INVALID, || format!("no matrix for job {number}"))?;
            source.repack(expert, job_codes, job_scales)
        };
        self.parallel.for_each_disjoint(jobs, &work, &mut |done, total| progress(&format!("\rweights {done}/{total}")))?;
        Ok(WeightArenas::new(codes, scales, vectors, layout.into_handles()))
    }

    /// Cuts `arena` at `places`, each the index of a first value and a count of values, in increasing order: one slice
    /// per place, an empty slice for a count of 0. `None` when two places overlap or a place runs past the end.
    fn cut<'v, T>(arena: &'v mut [T], places: &[(usize, usize)]) -> Option<Vec<&'v mut [T]>> {
        let (mut rest, mut start) = (arena, 0);
        let mut slices = Vec::with_capacity(places.len());
        for &(at, count) in places {
            if count == 0 {
                slices.push(<&mut [T]>::default());
                continue;
            }
            let (_, tail) = rest.split_at_mut_checked(at.checked_sub(start)?)?;
            let (slice, tail) = tail.split_at_mut_checked(count)?;
            slices.push(slice);
            (rest, start) = (tail, at + count);
        }
        Some(slices)
    }
}
