use std::collections::BTreeMap;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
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
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_types::ModelConfig;
use crate::domain::model::model_types::TensorRef;

/// Loads the target (zone C): its weights go on the GPU through the weights service, then each tensor that V1's engine
/// names is found once, by the name `TensorName` renders, into the typed tables that the dispatches read.
pub struct TargetLoaderService<'a> {
    weights: &'a WeightsService,
}

impl<'a> TargetLoaderService<'a> {
    pub fn new(weights: &'a WeightsService) -> Self {
        Self { weights }
    }

    /// Puts the tensors of `target` on the GPU and builds their tables. A tensor that a table needs and the file lacks
    /// fails here, with V1's text, where V1 failed at its first dispatch.
    pub fn load<A: GpuInfrastructureInterface>(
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
