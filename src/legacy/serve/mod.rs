//! The chat completion server: one thread owns the GPU and serves every stream at once by
//! speculative decoding; the HTTP threads parse, tokenize and relay.

mod api;
pub mod scheduler;

pub use api::Api;
pub use scheduler::Scheduler;
