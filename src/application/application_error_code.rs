use crate::application::services::infrastructure::gpu::gpu_error_code;
use crate::domain::app_error::error_code_types::ErrorCode;

/// The codes of every owner of this layer.
pub const OWNERS: &[&[ErrorCode]] = &[gpu_error_code::ALL];
