//! quatuor: a local inference engine for Qwen4-35B-A3B with its DFlash2 draft on Apple silicon.

mod cli;
mod engine;
mod formats;
mod gpu;
mod lab;
mod model;
mod reference;
mod serve;
mod text;

fn main() -> anyhow::Result<()> {
    cli::run()
}
