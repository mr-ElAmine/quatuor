//! File formats of the model weights: GGUF for the target, safetensors for the draft.

pub mod gguf;
pub mod quant;
mod quant_tables;
pub mod repack;
pub mod safetensors;
