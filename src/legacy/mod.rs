//! The V1 code, moved as is: it leaves `legacy/` module by module as V1.5 replaces it.

mod cli;
mod engine;
mod formats;
mod gpu;
mod lab;
pub mod legacy_error_code;
pub mod legacy_shim;
mod model;
mod reference;
mod serve;
#[cfg(test)]
mod test;
mod text;
