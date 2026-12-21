use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::draft::draft_error_code::{DRAFT_TENSOR_MISSING, DRAFT_WEIGHT_MISSING, DRAFT_WIDTH_INVALID};
use crate::application::services::model::draft::draft_model_service::{DraftModelService, DraftScratch};
use crate::application::services::model::draft::draft_weights_constants::ATTENTION;
use crate::application::services::model::draft::draft_weights_constants::ATTENTION_BASE;
use crate::application::services::model::draft::draft_weights_constants::DOWN;
use crate::application::services::model::draft::draft_weights_constants::FC;
use crate::application::services::model::draft::draft_weights_constants::GATE;
use crate::application::services::model::draft::draft_weights_constants::HEAD;
use crate::application::services::model::draft::draft_weights_constants::HIDDEN_NORM;
use crate::application::services::model::draft::draft_weights_constants::INPUT_NORM;
use crate::application::services::model::draft::draft_weights_constants::K;
use crate::application::services::model::draft::draft_weights_constants::K_NORM;
use crate::application::services::model::draft::draft_weights_constants::MLP;
use crate::application::services::model::draft::draft_weights_constants::MLP_BASE;
use crate::application::services::model::draft::draft_weights_constants::NORM;
use crate::application::services::model::draft::draft_weights_constants::O;
use crate::application::services::model::draft::draft_weights_constants::POST_NORM;
use crate::application::services::model::draft::draft_weights_constants::PREDECESSOR;
use crate::application::services::model::draft::draft_weights_constants::Q;
use crate::application::services::model::draft::draft_weights_constants::Q_NORM;
use crate::application::services::model::draft::draft_weights_constants::SELECTOR;
use crate::application::services::model::draft::draft_weights_constants::SUCCESSOR;
use crate::application::services::model::draft::draft_weights_constants::UP;
use crate::application::services::model::draft::draft_weights_constants::V;
use crate::application::services::model::draft::draft_weights_types::{DraftLayerWeights, DraftMatrix, DraftWeights};
use crate::application::services::model::draft_file::validation::tensor_name_schema::DraftTensorName;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::model::weights::weights_types::{WeightHandle, WeightSource};
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::{MAX_ROWS, VERIFY_ROWS};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::{D_BLOCK, D_TOP, DraftRow};

pub struct DraftLoaderService<'a> {
    weights: &'a WeightsService,
    target: &'a dyn TargetFileServiceInterface,
}

impl<'a> DraftLoaderService<'a> {
    pub fn new(weights: &'a WeightsService, target: &'a dyn TargetFileServiceInterface) -> Self {
        Self { weights, target }
    }

    fn tables<A: GpuInfrastructureInterface>(
        &self,
        gpu: &GpuService<A>,
        settled: &GpuSettled,
        sources: &[WeightSource<'_>],
        layers: usize,
    ) -> Result<DraftWeights<A>, AppError> {
        let (codes, scales, vectors, handles) = self.weights.load(gpu, settled, sources, &mut |_| ())?.into_parts();
        let head = DraftTensorName::new(None, HEAD, true).render();
        let names = sources.iter().map(|source| if matches!(source, WeightSource::TargetRows(..)) { head.as_str() } else { source.tensor().name() });
        let handles: std::collections::BTreeMap<_, _> = names.zip(handles).collect();
        let matrix = |layer, part: &'static str| {
            let name = DraftTensorName::new(layer, part, true).render();
            match handles.get(name.as_str()) {
                Some(WeightHandle::Matrix(handle)) => Ok(DraftMatrix { handle: *handle, part }),
                _ => Err(AppError::new(DRAFT_WEIGHT_MISSING, format!("no matrix {name} on the GPU"))),
            }
        };
        let vector = |layer, part| {
            let name = DraftTensorName::new(layer, part, false).render();
            match handles.get(name.as_str()) {
                Some(WeightHandle::Vector { offset, .. }) => Ok(*offset),
                _ => Err(AppError::new(DRAFT_WEIGHT_MISSING, format!("no vector {name} on the GPU"))),
            }
        };
        let mut table = Vec::with_capacity(layers);
        for l in 0..layers {
            table.push(DraftLayerWeights {
                attention: matrix(Some(l), ATTENTION)?,
                q: matrix(Some(l), Q)?,
                k: matrix(Some(l), K)?,
                v: matrix(Some(l), V)?,
                o: matrix(Some(l), O)?,
                mlp: matrix(Some(l), MLP)?,
                gate: matrix(Some(l), GATE)?,
                up: matrix(Some(l), UP)?,
                down: matrix(Some(l), DOWN)?,
                input_norm: vector(Some(l), INPUT_NORM)?,
                post_norm: vector(Some(l), POST_NORM)?,
                attention_base: vector(Some(l), ATTENTION_BASE)?,
                mlp_base: vector(Some(l), MLP_BASE)?,
                q_norm: vector(Some(l), Q_NORM)?,
                k_norm: vector(Some(l), K_NORM)?,
            });
        }
        Ok(DraftWeights {
            codes,
            scales,
            vectors,
            layers: table,
            fc: matrix(None, FC)?,
            head: matrix(None, HEAD)?,
            selector: matrix(None, SELECTOR)?,
            hidden_norm: vector(None, HIDDEN_NORM)?,
            norm: vector(None, NORM)?,
        })
    }

    pub fn load<'f, A: GpuInfrastructureInterface>(
        &self,
        gpu: &GpuService<A>,
        settled: &GpuSettled,
        file: &'f dyn DraftFileServiceInterface,
        slots: usize,
        context: usize,
        vocab: usize,
    ) -> Result<DraftModelService<'f, A>, AppError> {
        let target_file = self.target;
        let config = file.config().clone();
        let width = target_file.config().embd();
        if config.embd() != width {
            return Err(AppError::new(DRAFT_WIDTH_INVALID, format!("the draft's rows are {} wide, the target's {width}", config.embd())));
        }
        let types = target_file.vocabulary().types();
        let vocab_rows = target_file.config().vocab();
        let bound = if vocab == 0 { vocab_rows } else { vocab };
        let head_ids: Vec<u32> = (0..vocab_rows).filter(|&id| id < bound || matches!(types.get(id), Some(3 | 4))).map(|id| id as u32).collect();
        let head_rows = head_ids.len();
        let sources = WeightsService::draft_sources(file, target_file, &head_ids)?;

        let weights = self.tables(gpu, settled, &sources, config.layers())?;
        let table_bytes = |name: &str| {
            let tensor = file.tensors().iter().find(|t| t.name() == name).or_fail(DRAFT_TENSOR_MISSING, || format!("missing tensor {name}"))?;
            Ok::<_, AppError>(file.bytes(tensor))
        };
        let codebook = |table: &[u8]| -> Vec<u8> {
            let width = config.rank() * 2;
            head_ids.iter().flat_map(|&id| table[id as usize * width..(id as usize + 1) * width].iter().copied()).collect()
        };
        let predecessor_codebook = table_bytes(PREDECESSOR)?;
        let predecessor = gpu.buffer_from(&codebook(predecessor_codebook))?;
        let successor = gpu.buffer_from(&codebook(table_bytes(SUCCESSOR)?))?;
        let floats = |count: usize| gpu.floats(count.max(1));
        let half = config.head() / 2;
        let mut table = Vec::with_capacity(context * half * 2);
        for pos in 0..context {
            for i in 0..half {
                let theta = pos as f64 * config.rope_base().powf(-2.0 * i as f64 / config.head() as f64);
                let (sin, cos) = theta.sin_cos();
                table.extend_from_slice(&[cos as f32, sin as f32]);
            }
        }
        let mut mask_row = vec![0f32; config.embd()];
        target_file.embedding_row(config.mask(), &mut mask_row)?;
        // A proposal runs up to VERIFY_ROWS rows; an ingest up to MAX_ROWS.
        let (r, v, e, kv) = (MAX_ROWS, VERIFY_ROWS, config.embd(), config.kv_heads() * config.head());
        // Share the saving across concurrent streams. Keep single-stream storage linear.
        // A whole ingest must fit without two threads storing into the same row.
        let cache_rows = if slots > 1 { context.min(config.window().max(MAX_ROWS)) } else { context };
        let cache = slots * config.layers() * cache_rows * kv;
        Ok(DraftModelService {
            scratch: DraftScratch { rows: Vec::with_capacity(MAX_ROWS), proposals: Vec::with_capacity(VERIFY_ROWS / D_BLOCK) },
            head_ids,
            keys: floats(cache)?,
            values: floats(cache)?,
            rope: gpu.buffer_from(&table)?,
            h: floats(v * e)?,
            hn: floats(v * e)?,
            dynamic: floats(v * 512)?,
            xa: floats(v * e)?,
            q: floats(v * config.heads() * config.head())?,
            kb: floats(v * kv)?,
            vb: floats(v * kv)?,
            att: floats(v * config.heads() * config.head())?,
            ao: floats(v * e)?,
            gate: floats(v * config.ffn())?,
            up: floats(v * config.ffn())?,
            logits: floats(v * head_rows)?,
            top_index: floats(v * D_TOP)?,
            top_value: floats(v * D_TOP)?,
            log_sum: floats(v)?,
            select: floats(v * config.rank())?,
            predecessor,
            successor,
            anchor_rows: gpu.buffer(v / D_BLOCK * config.rank() * 2)?,
            chosen: floats(v)?,
            chosen_probability: floats(v)?,
            rows: gpu.buffer(v * size_of::<DraftRow>())?,
            ctx: floats(r * e)?,
            ctx_n: floats(r * e)?,
            kx: floats(r * kv)?,
            vx: floats(r * kv)?,
            ctx_rows: gpu.buffer(r * size_of::<DraftRow>())?,
            filled: vec![0; slots],
            mask_row,
            context,
            cache_rows,
            weights,
            predecessor_codebook,
            config,
        })
    }
}
