use crate::domain::app_error::error_code_types::ErrorCode;
use crate::infrastructure::console::console_error_code;
use crate::infrastructure::files::files_error_code;
use crate::infrastructure::gguf::gguf_error_code;
use crate::infrastructure::gpu::gpu_error_code;
use crate::infrastructure::mmap::mmap_error_code;
use crate::infrastructure::server::server_error_code;
use crate::infrastructure::tensor_file::tensor_file_error_code;
use crate::infrastructure::tokenizer::tokenizer_error_code;

/// The codes of every owner of this layer.
pub const OWNERS: &[&[ErrorCode]] = &[
    tokenizer_error_code::ALL,
    server_error_code::ALL,
    console_error_code::ALL,
    files_error_code::ALL,
    gguf_error_code::ALL,
    gpu_error_code::ALL,
    mmap_error_code::ALL,
    tensor_file_error_code::ALL,
];
