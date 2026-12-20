use crate::application::services::decoding::decoder::decoder_error_code;
use crate::application::services::infrastructure::gguf::gguf_error_code;
use crate::application::services::infrastructure::gpu::gpu_error_code;
use crate::application::services::infrastructure::tensor_file::tensor_file_error_code;
use crate::application::services::journal::journal_error_code;
use crate::application::services::model::access::model_access_error_code;
use crate::application::services::model::draft::draft_error_code;
use crate::application::services::model::draft_file::draft_file_error_code;
use crate::application::services::model::model_config::model_config_error_code;
use crate::application::services::model::reference::reference_error_code;
use crate::application::services::model::target::target_error_code;
use crate::application::services::model::target_file::target_file_error_code;
use crate::application::services::model::weights::weights_error_code;
use crate::application::services::profile::profile_error_code;
use crate::application::services::serving::queue::queue_error_code;
use crate::application::services::serving::scheduler::scheduler_error_code;
use crate::application::services::text::chat_template::chat_error_code;
use crate::application::usecases::agree::agreement_error_code;
use crate::application::usecases::check::fixtures_error_code;
use crate::application::usecases::lab::lab_error_code;
use crate::application::usecases::output_error_code;
use crate::application::usecases::run::run_error_code;
use crate::domain::app_error::error_code_types::ErrorCode;

/// The codes of every owner of this layer.
pub const OWNERS: &[&[ErrorCode]] = &[
    lab_error_code::ALL,
    agreement_error_code::ALL,
    fixtures_error_code::ALL,
    output_error_code::ALL,
    model_access_error_code::ALL,
    scheduler_error_code::ALL,
    queue_error_code::ALL,
    run_error_code::ALL,
    profile_error_code::ALL,
    journal_error_code::ALL,
    chat_error_code::ALL,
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
