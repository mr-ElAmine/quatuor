use crate::application::services::decoding::decoder::decoder_error_code;
use crate::application::services::infrastructure::gguf::gguf_error_code;
use crate::application::services::infrastructure::gpu::gpu_error_code;
use crate::application::services::infrastructure::tensor_file::tensor_file_error_code;
use crate::application::services::model::draft::draft_error_code;
use crate::application::services::model::draft_file::draft_file_error_code;
use crate::application::services::model::model_config::model_config_error_code;
use crate::application::services::model::reference::reference_error_code;
use crate::application::services::model::target::target_error_code;
use crate::application::services::model::target_file::target_file_error_code;
use crate::application::services::model::weights::weights_error_code;
use crate::domain::app_error::error_code_types::ErrorCode;

/// The codes of every owner of this layer.
pub const OWNERS: &[&[ErrorCode]] = &[
    reference_error_code::ALL,
    decoder_error_code::ALL,
    draft_error_code::ALL,
    gguf_error_code::ALL,
    gpu_error_code::ALL,
    tensor_file_error_code::ALL,
    draft_file_error_code::ALL,
    model_config_error_code::ALL,
    target_error_code::ALL,
    target_file_error_code::ALL,
    weights_error_code::ALL,
];
