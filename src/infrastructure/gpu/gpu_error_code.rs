use crate::domain::app_error::error_codes_macro::error_codes;

error_codes! {
    GPU_DEVICE_MISSING,
    GPU_LIBRARY_FAILED,
    GPU_KERNEL_MISSING,
    GPU_PIPELINE_FAILED,
    GPU_BUFFER_FAILED,
    GPU_COMMANDS_FAILED,
    GPU_EXECUTION_FAILED,
    GPU_TIMER_FAILED,
}
