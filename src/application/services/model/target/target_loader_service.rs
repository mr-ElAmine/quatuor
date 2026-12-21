use std::collections::BTreeMap;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::linear::linear_service::LinearService;
use crate::application::services::model::target::target_buffers_types::PleRowCache;
use crate::application::services::model::target::target_buffers_types::PleSet;
use crate::application::services::model::target::target_buffers_types::TargetActivations;
use crate::application::services::model::target::target_buffers_types::TargetScratch;
use crate::application::services::model::target::target_buffers_types::TargetState;
use crate::application::services::model::target::target_error_code::TARGET_CONTEXT_INVALID;
use crate::application::services::model::target::target_error_code::TARGET_INDEXER_UNSUPPORTED;
use crate::application::services::model::target::target_error_code::TARGET_THREADS_EXCEEDED;
use crate::application::services::model::target::target_error_code::TARGET_VECTOR_OFFSET_INVALID;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_constants::ATTN_K;
use crate::application::services::model::target::target_weights_constants::ATTN_K_NORM;
use crate::application::services::model::target::target_weights_constants::ATTN_OUTPUT;
use crate::application::services::model::target::target_weights_constants::ATTN_Q;
use crate::application::services::model::target::target_weights_constants::ATTN_Q_NORM;
use crate::application::services::model::target::target_weights_constants::ATTN_QKV_GATE;
use crate::application::services::model::target::target_weights_constants::ATTN_V;
use crate::application::services::model::target::target_weights_constants::FFN_DOWN_EXPS;
use crate::application::services::model::target::target_weights_constants::FFN_DOWN_SHEXP;
use crate::application::services::model::target::target_weights_constants::FFN_GATE_EXPS;
use crate::application::services::model::target::target_weights_constants::FFN_GATE_INP;
use crate::application::services::model::target::target_weights_constants::FFN_GATE_INP_SHEXP;
use crate::application::services::model::target::target_weights_constants::FFN_GATE_SHEXP;
use crate::application::services::model::target::target_weights_constants::FFN_UP_EXPS;
use crate::application::services::model::target::target_weights_constants::FFN_UP_SHEXP;
use crate::application::services::model::target::target_weights_constants::HC_ATTN_DOWN;
use crate::application::services::model::target::target_weights_constants::HC_ATTN_NORM;
use crate::application::services::model::target::target_weights_constants::HC_ATTN_UP;
use crate::application::services::model::target::target_weights_constants::HC_FFN_DOWN;
use crate::application::services::model::target::target_weights_constants::HC_FFN_NORM;
use crate::application::services::model::target::target_weights_constants::HC_FFN_UP;
use crate::application::services::model::target::target_weights_constants::INDEXER_K_NORM;
use crate::application::services::model::target::target_weights_constants::INDEXER_K_PROJ;
use crate::application::services::model::target::target_weights_constants::INDEXER_Q_NORM;
use crate::application::services::model::target::target_weights_constants::INDEXER_Q_PROJ;
use crate::application::services::model::target::target_weights_constants::OUTPUT;
use crate::application::services::model::target::target_weights_constants::OUTPUT_HC_DOWN;
use crate::application::services::model::target::target_weights_constants::OUTPUT_HC_NORM;
use crate::application::services::model::target::target_weights_constants::OUTPUT_HC_UP;
use crate::application::services::model::target::target_weights_constants::PLE_CONV1D;
use crate::application::services::model::target::target_weights_constants::PLE_KEY;
use crate::application::services::model::target::target_weights_constants::PLE_NORM_CONV;
use crate::application::services::model::target::target_weights_constants::PLE_NORM_KEY;
use crate::application::services::model::target::target_weights_constants::PLE_NORM_QUERY;
use crate::application::services::model::target::target_weights_constants::PLE_VALUE;
use crate::application::services::model::target::target_weights_constants::SSM_A;
use crate::application::services::model::target::target_weights_constants::SSM_BETA_ALPHA;
use crate::application::services::model::target::target_weights_constants::SSM_CONV1D;
use crate::application::services::model::target::target_weights_constants::SSM_DT_BIAS;
use crate::application::services::model::target::target_weights_constants::SSM_NORM;
use crate::application::services::model::target::target_weights_constants::SSM_OUT;
use crate::application::services::model::target::target_weights_types::FfnWeights;
use crate::application::services::model::target::target_weights_types::GdnWeights;
use crate::application::services::model::target::target_weights_types::HcWeights;
use crate::application::services::model::target::target_weights_types::HeadWeights;
use crate::application::services::model::target::target_weights_types::IndexerWeights;
use crate::application::services::model::target::target_weights_types::LayerWeights;
use crate::application::services::model::target::target_weights_types::MixerWeights;
use crate::application::services::model::target::target_weights_types::PleWeights;
use crate::application::services::model::target::target_weights_types::QsaWeights;
use crate::application::services::model::target::target_weights_types::TargetMatrix;
use crate::application::services::model::target::target_weights_types::TargetVector;
use crate::application::services::model::target::target_weights_types::TargetWeights;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::model::weights::weights_types::WeightHandle;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::ATT_SIMD_GROUPS;
use crate::domain::decoding::decoding_constants::GDN_THREADS;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_constants::STAGE_ROWS_EXPERTS;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::ATT_CHUNKS;
use crate::domain::kernel::kernel_abi_types::GROUP_SLICE;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::kernel::kernel_abi_types::IDX_BLOCK;
use crate::domain::kernel::kernel_abi_types::IDX_DIM;
use crate::domain::kernel::kernel_abi_types::IDX_HEADS;
use crate::domain::kernel::kernel_abi_types::IDX_TOP;
use crate::domain::kernel::kernel_abi_types::PLAN_PAIRS;
use crate::domain::kernel::kernel_abi_types::Row;
use crate::domain::kernel::kernel_abi_types::TILE_PAIRS;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;
use crate::domain::model::model_types::ModelConfig;
use crate::domain::model::model_types::TensorRef;

/// Loads the target (zone C): V1's eager checks, its weights on the GPU through the weights service and their typed
/// tables (each tensor that V1's engine names, found once by the name `TensorName` renders), then the buffers that its
/// blocks read, in the order of V1's `Engine::new`.
pub struct TargetLoaderService<'a> {
    weights: &'a WeightsService,
}

impl<'a> TargetLoaderService<'a> {
    pub fn new(weights: &'a WeightsService) -> Self {
        Self { weights }
    }

    /// The target of `target` for `slots` streams of `context` positions each. `taps`: layers whose stream mean the taps
    /// keep; `captures`: layers whose next layer's block input the captures keep, for the draft. The indexer's shape and
    /// the threads of three kernels are checked first, as V1 did, with V1's texts.
    pub fn load<'t, A: GpuInfrastructureInterface>(
        &self,
        gpu: &mut GpuService<A>,
        target: &'t dyn TargetFileServiceInterface,
        slots: usize,
        context: usize,
        taps: Vec<usize>,
        captures: Vec<usize>,
        progress: &mut dyn FnMut(&str),
    ) -> Result<TargetModelService<'t, A>, AppError> {
        let config = target.config().clone();
        // Past the indexer's top_k tokens, QSA attends sparsely (kernels/model.metal, IDX_*).
        let indexer = context > config.attn().indexer_top_k();
        if indexer {
            let at = &config.attn();
            if at.indexer_heads() != IDX_HEADS || at.indexer_head() != IDX_DIM || at.pool() != IDX_BLOCK || at.indexer_top_k() != IDX_TOP * IDX_BLOCK {
                return Err(AppError::new(
                    TARGET_INDEXER_UNSUPPORTED,
                    format!("the indexer kernels are built for {IDX_HEADS} heads of {IDX_DIM} and {IDX_TOP} blocks of {IDX_BLOCK}"),
                ));
            }
            if !context.is_multiple_of(IDX_BLOCK) {
                return Err(AppError::new(TARGET_CONTEXT_INVALID, format!("a context past {} positions is a multiple of {IDX_BLOCK}", at.indexer_top_k())));
            }
        }
        for (kernel, threads) in [(ModelKernel::GdnStep, GDN_THREADS), (ModelKernel::QsaPrep, 576), (ModelKernel::Argmax, 1024)] {
            let max = gpu.max_threads(Kernel::Model(kernel))? as usize;
            if max < threads {
                return Err(AppError::new(TARGET_THREADS_EXCEEDED, format!("{kernel} runs {threads} threads per group, the GPU allows {max}")));
            }
        }
        let settled = gpu.settle(None)?;
        let weights = self.load_weights(gpu, &settled, target, progress)?;
        let mut kind_index = Vec::with_capacity(config.layers());
        let (mut gdn_layers, mut qsa_layers) = (0, 0);
        for &recurrent in config.recurrent() {
            let counter = if recurrent { &mut gdn_layers } else { &mut qsa_layers };
            kind_index.push(*counter);
            *counter += 1;
        }
        let mut offsets = Vec::with_capacity(2 * gdn_layers);
        for il in 0..config.layers() {
            if let MixerWeights::Gdn(gdn) = weights.layer(il).mixer() {
                for vector in [gdn.dt_bias(), gdn.a()] {
                    let offset = match u32::try_from(vector.offset() / 4) {
                        Ok(offset) => offset,
                        Err(error) => return Err(AppError::new(TARGET_VECTOR_OFFSET_INVALID, error.to_string())),
                    };
                    offsets.push(offset);
                }
            }
        }
        let gdn_vectors = gpu.buffer_from(&offsets)?;
        let state = Self::state(gpu, &config, slots, context, indexer, (gdn_layers, qsa_layers))?;
        let a = Self::activations(gpu, &config, (slots, context), indexer, gdn_layers, &captures, &taps)?;
        let rope = Self::rope(gpu, &config, context)?;
        let scratch = Self::scratch(&config, slots);
        Ok(TargetModelService {
            target_file: target,
            config,
            weights,
            slots,
            context,
            indexer,
            kind_index,
            gdn_vectors,
            gdn_layers,
            qsa_layers,
            state,
            a,
            rope,
            taps,
            captures,
            half_experts: false,
            linear: LinearService::new(false),
            tile_rows: STAGE_ROWS_EXPERTS,
            history: (0..slots).map(|_| Vec::with_capacity(context)).collect(),
            settled,
            committing: None,
            verified: Vec::with_capacity(slots),
            uncommitted: false,
            scratch,
        })
    }

    pub(super) fn ple_cache(sets: usize, width: usize, heads: usize) -> PleRowCache {
        PleRowCache::new(vec![PleSet::default(); sets], vec![0.0; sets * PleSet::WAYS * width], Vec::with_capacity(heads), width)
    }

    /// The host buffers of the cycles of `slots` slots, reserved once: a cycle refills them in place.
    fn scratch(config: &ModelConfig, slots: usize) -> TargetScratch {
        let heads = config.ple().heads();
        TargetScratch {
            ple_cache: Self::ple_cache(1 << 13, config.ple().head(), heads),
            lengths: Vec::with_capacity(slots),
            groups: Vec::with_capacity(slots),
            infos: Vec::with_capacity(MAX_ROWS),
            last: Vec::with_capacity(slots),
            tokens: Vec::with_capacity(MAX_ROWS),
            row: vec![0.0; config.embd()],
            ple_rows: Vec::with_capacity(MAX_ROWS * heads),
            table_rows: vec![0; heads],
        }
    }

    /// Puts the tensors of `target` on the GPU and builds their tables. A tensor that a table needs and the file lacks
    /// fails here, with V1's text, where V1 failed at its first dispatch.
    fn load_weights<A: GpuInfrastructureInterface>(
        &self,
        gpu: &GpuService<A>,
        settled: &GpuSettled,
        target: &dyn TargetFileServiceInterface,
        progress: &mut dyn FnMut(&str),
    ) -> Result<TargetWeights<A>, AppError> {
        let (codes, scales, vectors, handles) = self.weights.load(gpu, settled, &WeightsService::target_sources(target), progress)?.into_parts();
        let (layers, head) = Self::tables(target.config(), target.tensors(), &handles)?;
        Ok(TargetWeights::new(codes, scales, vectors, layers, head))
    }

    /// The recurrent states and KV caches of `slots` slots of `context` positions, for `(GDN layers, QSA layers)`.
    fn state<A: GpuInfrastructureInterface>(
        gpu: &GpuService<A>,
        config: &ModelConfig,
        slots: usize,
        context: usize,
        indexer: bool,
        (gdn_layers, qsa_layers): (usize, usize),
    ) -> Result<TargetState<A>, AppError> {
        let g = &config.gdn();
        let at = &config.attn();
        let width = config.streams() * config.embd();
        Ok(TargetState {
            conv: gpu.floats(slots * gdn_layers * (g.conv_kernel() - 1) * g.conv_dim())?,
            // In half: the recurrent rule runs in float, and the state is read and written once
            // per cycle.
            ssm: gpu.buffer(slots * gdn_layers * g.value_heads() * g.head() * g.head() * 2)?,
            keys: gpu.buffer(slots * qsa_layers * context * at.kv_heads() * at.head() * 2)?,
            values: gpu.buffer(slots * qsa_layers * context * at.kv_heads() * at.head() * 2)?,
            index_keys: gpu.buffer(if indexer { slots * qsa_layers * context * IDX_DIM * 2 } else { 16 })?,
            index_blocks: gpu.buffer(if indexer { slots * qsa_layers * context / IDX_BLOCK * IDX_DIM * 2 } else { 16 })?,
            ple: gpu.floats(slots * (config.ple().conv_kernel() - 1) * config.ple().ngram() * width)?,
        })
    }

    /// With n rows, QSA launches at most `ceil(ATT_SIMD_GROUPS / (kv_heads * n))`
    /// chunks per row. Rounding up costs at most n - 1 extra row/chunk pairs.
    pub(super) fn attention_parts(kv_heads: usize) -> usize {
        (ATT_SIMD_GROUPS.div_ceil(kv_heads) + MAX_ROWS - 1).min(MAX_ROWS * ATT_CHUNKS)
    }

    /// The activations of a cycle, sized for `MAX_ROWS` rows (the logits for `VERIFY_ROWS`).
    fn activations<A: GpuInfrastructureInterface>(
        gpu: &GpuService<A>,
        config: &ModelConfig,
        (slots, context): (usize, usize),
        indexer: bool,
        gdn_layers: usize,
        captures: &[usize],
        taps: &[usize],
    ) -> Result<TargetActivations<A>, AppError> {
        let g = &config.gdn();
        let at = &config.attn();
        let width = config.streams() * config.embd();
        let taps_per_row = taps.len().max(1);
        let r = MAX_ROWS;
        let e = config.embd();
        let gdn_rows = (gdn_layers * VERIFY_ROWS).max(MAX_ROWS);
        // Use the compact allocation for concurrent streams with long contexts.
        let parts = if indexer && slots > 1 { Self::attention_parts(at.kv_heads()) } else { r * ATT_CHUNKS };
        Ok(TargetActivations {
            res: gpu.floats(r * width)?,
            xn: gpu.floats(r * width)?,
            lo: gpu.floats(r * (config.hc_rank() + config.streams()))?,
            act: gpu.floats(r * config.hc_rank())?,
            gate: gpu.floats(r * width)?,
            mixed: gpu.floats(r * e)?,
            mixed_h: gpu.buffer(r * e * 2)?,
            out: gpu.floats(r * e)?,
            qkvz: gpu.floats(gdn_rows * (g.conv_dim() + g.value_dim()))?,
            ba: gpu.floats(gdn_rows * 2 * g.value_heads())?,
            co: gpu.floats(gdn_rows * g.conv_dim())?,
            ple_stash: gpu.floats(r * width)?,
            captures: gpu.floats(r * captures.len().max(1) * e)?,
            gdn_gd: gpu.floats(r * 2 * g.value_heads())?,
            gdn_qk: gpu.floats(r * g.key_heads())?,
            gdn_y: gpu.floats(r * g.value_dim())?,
            qg: gpu.floats(r * 2 * at.heads() * at.head())?,
            kx: gpu.floats(r * at.kv_heads() * at.head())?,
            vx: gpu.floats(r * at.kv_heads() * at.head())?,
            queries: gpu.floats(r * at.heads() * at.head())?,
            attn: gpu.floats(r * at.heads() * at.head())?,
            attn_part: gpu.floats(parts * at.heads() * at.head())?,
            attn_ml: gpu.floats(parts * at.heads() * 2)?,
            index_qraw: gpu.floats(if indexer { r * IDX_HEADS * IDX_DIM } else { 4 })?,
            index_kraw: gpu.floats(if indexer { r * IDX_DIM } else { 4 })?,
            index_q: gpu.buffer(if indexer { r * IDX_HEADS * IDX_DIM * 2 } else { 16 })?,
            index_scores: gpu.floats(if indexer { r * context / IDX_BLOCK } else { 4 })?,
            index_lists: gpu.buffer(if indexer { r * IDX_TOP * 4 } else { 16 })?,
            router: gpu.floats(r * config.moe().experts())?,
            route: gpu.floats(config.layers() * r * config.moe().used() * 2)?,
            head_rows: gpu.buffer(VERIFY_ROWS * 4)?,
            head_in: gpu.floats(VERIFY_ROWS * e)?,
            shared_gate: gpu.floats(r)?,
            experts: gpu.floats(r * config.moe().used() * config.moe().ffn())?,
            experts_h: gpu.buffer(r * config.moe().used() * config.moe().ffn() * 2)?,
            moe: gpu.floats(r * e)?,
            shared_h: gpu.floats(r * config.moe().shared_ffn())?,
            shared_u: gpu.floats(r * config.moe().shared_ffn())?,
            plan: gpu.floats(PLAN_PAIRS + r * config.moe().used())?,
            group_counts: gpu.floats((r * config.moe().used()).div_ceil(GROUP_SLICE) * config.moe().experts())?,
            group_base: gpu.floats((r * config.moe().used()).div_ceil(GROUP_SLICE) * config.moe().experts())?,
            group_ranks: gpu.floats(r * config.moe().used())?,
            group_tiles: gpu.floats(1 + r * config.moe().used() / TILE_PAIRS + config.moe().experts())?,
            parts: gpu.floats(r * config.moe().used() * e)?,
            shared: gpu.floats(r * e)?,
            emb: gpu.floats(r * e)?,
            ple_key: gpu.floats(r * width)?,
            ple_value: gpu.floats(r * e)?,
            logits: gpu.floats(VERIFY_ROWS * config.vocab())?,
            tokens: gpu.floats(VERIFY_ROWS)?,
            rows: gpu.buffer(r * size_of::<Row>())?,
            groups: gpu.buffer(r * size_of::<Group>())?,
            taps: gpu.floats(r * taps_per_row * e)?,
            none: gpu.buffer(16)?,
        })
    }

    /// The rope table of `context` positions: the cosine and sine of each position's angle for each rotated pair.
    fn rope<A: GpuInfrastructureInterface>(gpu: &GpuService<A>, config: &ModelConfig, context: usize) -> Result<A::Buffer, AppError> {
        let at = &config.attn();
        let half = at.rope_dims() / 2;
        let mut table = Vec::with_capacity(context * half * 2);
        for pos in 0..context {
            for i in 0..half {
                let theta = pos as f64 * at.rope_base().powf(-2.0 * i as f64 / at.rope_dims() as f64);
                let (sin, cos) = theta.sin_cos();
                table.extend_from_slice(&[cos as f32, sin as f32]);
            }
        }
        gpu.buffer_from(&table)
    }

    /// The tables of the `layers` layers and of the head, from `tensors` and their handles `handles`, in the same order.
    /// A block gets the GDN or the QSA tables by `recurrent`, and the PLE layer its PLE tables; the indexer's tensors are
    /// kept when present.
    pub(super) fn tables(config: &ModelConfig, tensors: &[TensorRef], handles: &[WeightHandle]) -> Result<(Vec<LayerWeights>, HeadWeights), AppError> {
        let found: BTreeMap<&str, WeightHandle> = tensors.iter().map(TensorRef::name).zip(handles.iter().copied()).collect();
        let matrix = |name: &str, part: &'static str| match found.get(name) {
            Some(WeightHandle::Matrix(matrix)) => Some(TargetMatrix::new(*matrix, part)),
            Some(WeightHandle::Vector { .. }) | None => None,
        };
        let vector = |name: &str| match found.get(name) {
            Some(WeightHandle::Vector { offset, .. }) => Some(TargetVector::new(*offset)),
            Some(WeightHandle::Matrix(_)) | None => None,
        };
        let needed_matrix = |name: String, part: &'static str| {
            let Some(found) = matrix(&name, part) else {
                return Err(TargetMatrix::missing(&name));
            };
            Ok(found)
        };
        let needed_vector = |name: String| {
            let Some(found) = vector(&name) else {
                return Err(TargetVector::missing(&name));
            };
            Ok(found)
        };
        let mut layers = Vec::with_capacity(config.layers());
        for (il, &recurrent) in config.recurrent().iter().enumerate().take(config.layers()) {
            let block_matrix = |part| needed_matrix(TensorName::render(il, part), part);
            let block_vector = |part| needed_vector(TensorName::render(il, part));
            let hc = |norm, down, up| Ok::<_, AppError>(HcWeights::new(block_vector(norm)?, block_matrix(down)?, block_matrix(up)?));
            let hc_attn = hc(HC_ATTN_NORM, HC_ATTN_DOWN, HC_ATTN_UP)?;
            let mixer = if recurrent {
                let tail = |part| needed_vector(TensorName::render_tail(il, part));
                let (qkv_gate, beta_alpha, conv) = (block_matrix(ATTN_QKV_GATE)?, block_matrix(SSM_BETA_ALPHA)?, block_vector(SSM_CONV1D)?);
                MixerWeights::Gdn(GdnWeights::new(
                    qkv_gate,
                    beta_alpha,
                    conv,
                    tail(SSM_DT_BIAS)?,
                    tail(SSM_A)?,
                    block_vector(SSM_NORM)?,
                    block_matrix(SSM_OUT)?,
                ))
            } else {
                let indexer_matrix = |part| matrix(&TensorName::render(il, part), part);
                let indexer_vector = |part| vector(&TensorName::render(il, part));
                let (q_proj, k_proj) = (indexer_matrix(INDEXER_Q_PROJ), indexer_matrix(INDEXER_K_PROJ));
                let indexer = Box::new(IndexerWeights::new(il, q_proj, k_proj, indexer_vector(INDEXER_Q_NORM), indexer_vector(INDEXER_K_NORM)));
                let (q, k, v) = (block_matrix(ATTN_Q)?, block_matrix(ATTN_K)?, block_matrix(ATTN_V)?);
                MixerWeights::Qsa(QsaWeights::new(q, k, v, block_vector(ATTN_Q_NORM)?, block_vector(ATTN_K_NORM)?, block_matrix(ATTN_OUTPUT)?, indexer))
            };
            let hc_ffn = hc(HC_FFN_NORM, HC_FFN_DOWN, HC_FFN_UP)?;
            let (gate_inp, gate_shexp, up_shexp) = (block_matrix(FFN_GATE_INP)?, block_matrix(FFN_GATE_SHEXP)?, block_matrix(FFN_UP_SHEXP)?);
            let (gate_inp_shexp, gate_exps, up_exps) = (block_vector(FFN_GATE_INP_SHEXP)?, block_matrix(FFN_GATE_EXPS)?, block_matrix(FFN_UP_EXPS)?);
            let (down_exps, down_shexp) = (block_matrix(FFN_DOWN_EXPS)?, block_matrix(FFN_DOWN_SHEXP)?);
            let ffn = FfnWeights::new(gate_inp, gate_shexp, up_shexp, gate_inp_shexp, gate_exps, up_exps, down_exps, down_shexp);
            let ple = if il == config.ple().layer() {
                let (key, value, norm_key) = (block_matrix(PLE_KEY)?, block_matrix(PLE_VALUE)?, block_vector(PLE_NORM_KEY)?);
                Some(PleWeights::new(key, value, norm_key, block_vector(PLE_NORM_QUERY)?, block_vector(PLE_NORM_CONV)?, block_vector(PLE_CONV1D)?))
            } else {
                None
            };
            layers.push(LayerWeights::new(hc_attn, mixer, hc_ffn, ffn, ple));
        }
        let top_matrix = |part| needed_matrix(TensorName::render_top(part), part);
        let hc = HcWeights::new(needed_vector(TensorName::render_top(OUTPUT_HC_NORM))?, top_matrix(OUTPUT_HC_DOWN)?, top_matrix(OUTPUT_HC_UP)?);
        Ok((layers, HeadWeights::new(hc, top_matrix(OUTPUT)?)))
    }
}
