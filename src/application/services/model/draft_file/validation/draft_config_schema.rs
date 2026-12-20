use serde::Deserialize;
use serde::Serialize;

use crate::application::services::model::draft_file::draft_file_error_code::DRAFT_FILE_CONFIG_INVALID;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::kernel::kernel_abi_types::D_EMBD;
use crate::domain::kernel::kernel_abi_types::D_GROUPS;
use crate::domain::kernel::kernel_abi_types::D_HEAD;
use crate::domain::kernel::kernel_abi_types::D_KV;
use crate::domain::kernel::kernel_abi_types::D_Q_PER_KV;
use crate::domain::kernel::kernel_abi_types::D_TAPS;
use crate::domain::kernel::kernel_abi_types::D_TOP;
use crate::domain::model::model_types::DraftConfig;
use crate::domain::model::model_types::DraftShape;

/// The keys of the draft's config.json that the engine reads; every other key is left alone. The draft's manifest
/// holds these keys alone, written back by `Serialize`.
#[derive(Deserialize, Serialize)]
pub struct DraftConfigSchema {
    num_hidden_layers: Option<u64>,
    hidden_size: Option<u64>,
    num_attention_heads: Option<u64>,
    num_key_value_heads: Option<u64>,
    head_dim: Option<u64>,
    intermediate_size: Option<u64>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    sliding_window: Option<u64>,
    dflash_config: Option<DflashConfigSchema>,
}

/// The `dflash_config` object of the draft's config.json.
#[derive(Deserialize, Serialize, Default)]
pub struct DflashConfigSchema {
    target_layer_ids: Option<Vec<u64>>,
    mask_token_id: Option<u64>,
    block_size: Option<u64>,
    selector_top_k: Option<u64>,
    conv_kernel_size: Option<u64>,
    conv_group_size: Option<u64>,
    selector_rank: Option<u64>,
}

impl DraftConfigSchema {
    /// The config.json at `path`, already read.
    pub fn from_json(bytes: &[u8], path: &FilePath) -> Result<Self, AppError> {
        serde_json::from_slice(bytes).or_fail(DRAFT_FILE_CONFIG_INVALID, || format!("invalid draft config {path}"))
    }

    /// The draft's configuration, read and checked against the draft kernels in V1's order, with V1's texts.
    pub fn into_config(self) -> Result<DraftConfig, AppError> {
        let int =
            |value: Option<u64>, key: &str| value.map(|value| value as usize).or_fail(DRAFT_FILE_CONFIG_INVALID, || format!("no {key} in the draft config"));
        let dflash = self.dflash_config.unwrap_or_default();
        let shape = DraftShape::new(
            int(self.num_hidden_layers, "num_hidden_layers")?,
            int(self.hidden_size, "hidden_size")?,
            int(self.num_attention_heads, "num_attention_heads")?,
            int(self.num_key_value_heads, "num_key_value_heads")?,
            int(self.head_dim, "head_dim")?,
            int(self.intermediate_size, "intermediate_size")?,
            self.rms_norm_eps.or_fail(DRAFT_FILE_CONFIG_INVALID, || "no rms_norm_eps".to_owned())? as f32,
            self.rope_theta.or_fail(DRAFT_FILE_CONFIG_INVALID, || "no rope_theta".to_owned())?,
        );
        let targets = dflash.target_layer_ids.or_fail(DRAFT_FILE_CONFIG_INVALID, || "no target_layer_ids".to_owned())?;
        let mask = int(dflash.mask_token_id, "mask_token_id")? as u32;
        let config = DraftConfig::new(
            shape,
            targets.into_iter().map(|layer| layer as usize).collect(),
            mask,
            int(self.sliding_window, "sliding_window")?,
            int(dflash.selector_rank, "selector_rank")?,
        );
        if int(dflash.block_size, "block_size")? != D_BLOCK {
            return Err(AppError::new(DRAFT_FILE_CONFIG_INVALID, format!("the draft's block is not {D_BLOCK} rows")));
        }
        if int(dflash.selector_top_k, "selector_top_k")? != D_TOP {
            return Err(AppError::new(DRAFT_FILE_CONFIG_INVALID, format!("the selector does not keep {D_TOP} candidates")));
        }
        if int(dflash.conv_kernel_size, "conv_kernel_size")? != D_TAPS || int(dflash.conv_group_size, "conv_group_size")? != D_EMBD / D_GROUPS {
            return Err(AppError::new(DRAFT_FILE_CONFIG_INVALID, "the kernels take two-tap convolutions in groups of 16".to_owned()));
        }
        if config.embd() != D_EMBD || config.head() != D_HEAD || config.kv_heads() != D_KV / D_HEAD || config.heads() != D_Q_PER_KV * D_KV / D_HEAD {
            return Err(AppError::new(
                DRAFT_FILE_CONFIG_INVALID,
                "kernels/draft.metal takes 2048 wide rows, 16 query heads and 2 key-value heads of 128".to_owned(),
            ));
        }
        Ok(config)
    }
}
