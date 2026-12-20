use std::sync::Arc;

use crate::application::services::model::model_config::model_config_error_code::MODEL_CONFIG_INVALID;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::model::model_gguf_types::GgufModel;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::model::model_ple_types::Ple;
use crate::domain::model::model_ple_types::PleHash;
use crate::domain::model::model_types::Attention;
use crate::domain::model::model_types::AttentionIndexer;
use crate::domain::model::model_types::Gdn;
use crate::domain::model::model_types::ModelConfig;
use crate::domain::model::model_types::ModelShape;
use crate::domain::model::model_types::Moe;

/// The hyperparameters of a `qwen4exp` model, read from its GGUF metadata with V1's texts (V1 `Config::from_gguf`).
pub struct ModelConfigService {
    gguf: Arc<dyn GgufServiceInterface>,
}

impl ModelConfigService {
    /// The one architecture this engine runs.
    const ARCHITECTURE: &str = "qwen4exp";

    pub fn new(gguf: Arc<dyn GgufServiceInterface>) -> Self {
        Self { gguf }
    }

    /// The configuration of the model, read key by key in V1's order, so that a missing key fails as in V1.
    pub fn read(&self, model: &GgufModel) -> Result<ModelConfig, AppError> {
        let arch = self.gguf.meta_str(model, "general.architecture")?;
        if arch != Self::ARCHITECTURE {
            return Err(AppError::new(MODEL_CONFIG_INVALID, format!("unsupported architecture {arch}")));
        }
        let int = |key: &str| -> Result<usize, AppError> { Ok(self.gguf.meta_u64(model, &format!("{}.{key}", Self::ARCHITECTURE))? as usize) };
        let float = |key: &str| self.gguf.meta_f64(model, &format!("{}.{key}", Self::ARCHITECTURE));
        let array = |key: &str| self.gguf.meta_u64_array(model, &format!("{}.{key}", Self::ARCHITECTURE));
        let all = int("block_count")?;
        let layers = all.checked_sub(int("nextn_predict_layers")?).or_fail(MODEL_CONFIG_INVALID, || "more MTP layers than blocks".to_owned())?;
        let recurrent: Vec<bool> = model
            .key_values()
            .get(&format!("{}.attention.recurrent_layers", Self::ARCHITECTURE))
            .and_then(GgufValue::as_array)
            .or_fail(MODEL_CONFIG_INVALID, || "missing recurrent_layers".to_owned())?
            .iter()
            .take(layers)
            .map(|value| matches!(value, GgufValue::Bool(true)))
            .collect();
        if recurrent.len() != layers {
            return Err(AppError::new(MODEL_CONFIG_INVALID, "one layer kind per layer".to_owned()));
        }
        let ratios = array("attention.compress_ratios")?;
        let pool = ratios.iter().copied().find(|&ratio| ratio > 0).unwrap_or(0) as usize;
        let ple_layers = array("ple.layers")?;
        let [ple_layer] = ple_layers[..] else {
            return Err(AppError::new(MODEL_CONFIG_INVALID, "one PLE layer".to_owned()));
        };
        let name = TensorName::render_top("token_embd");
        let embedding = model.tensors().get(&name).or_fail(MODEL_CONFIG_INVALID, || format!("missing tensor {name}"))?;
        let vocab = embedding.dims().iter().skip(1).product::<u64>() as usize;
        // The struct literal of V1 read its fields in this order.
        let embd = int("embedding_length")?;
        let shape = ModelShape::new(
            layers,
            embd,
            vocab,
            float("attention.layer_norm_rms_epsilon")? as f32,
            int("hyper_connection.count")?,
            int("hyper_connection.low_rank")?,
        );
        let gdn = Gdn::new(int("ssm.conv_kernel")?, int("ssm.state_size")?, int("ssm.group_count")?, int("ssm.time_step_rank")?);
        let (heads, kv_heads, head) = (int("attention.head_count")?, int("attention.head_count_kv")?, int("attention.key_length")?);
        let (rope_dims, rope_base) = (int("rope.dimension_count")?, float("rope.freq_base")?);
        let indexer = AttentionIndexer::new(int("attention.indexer.head_count")?, int("attention.indexer.key_length")?, int("attention.indexer.top_k")?, pool);
        let attn = Attention::new(heads, kv_heads, head, rope_dims, rope_base, indexer);
        let moe = Moe::new(int("expert_count")?, int("expert_used_count")?, int("expert_feed_forward_length")?, int("expert_shared_feed_forward_length")?);
        let (ngram, heads_per_ngram, ple_conv_kernel) = (int("ple.ngram_size")?, int("ple.heads_per_ngram")?, int("ple.conv_kernel")?);
        let (ple_head, ple_eos) = (int("embedding_length_per_layer_input")?, int("ple.eos_token_id")? as u32);
        let (multipliers, offsets, vocab_sizes) = (array("ple.layer_multipliers")?, array("ple.head_offsets")?, array("ple.head_vocab_sizes")?);
        let ple_heads = ngram.saturating_sub(1) * heads_per_ngram;
        let checks = [
            (multipliers.len() >= ngram, "one PLE multiplier per n-gram position"),
            (offsets.len() >= ple_heads, "one PLE offset per head"),
            (ple_heads * ple_head == embd, "the PLE heads fill the embedding"),
            (gdn.value_heads().is_multiple_of(gdn.key_heads()), "value heads group key heads"),
            (heads.is_multiple_of(kv_heads), "query heads group key heads"),
            // V1 divided by these sizes without a check; a missing or empty table now fails here.
            (vocab_sizes.len() >= ple_heads && !vocab_sizes.contains(&0), "one PLE table size per head, none empty"),
        ];
        if let Some((_, text)) = checks.iter().find(|(holds, _)| !holds) {
            return Err(AppError::new(MODEL_CONFIG_INVALID, (*text).to_owned()));
        }
        let ple = Ple::new(ple_layer as usize, ngram, heads_per_ngram, ple_conv_kernel, ple_head, ple_eos, PleHash::new(multipliers, offsets, vocab_sizes));
        Ok(ModelConfig::new(shape, recurrent, gdn, attn, moe, ple))
    }
}
