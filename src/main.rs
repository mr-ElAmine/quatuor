//! quatuor: a local inference engine for Qwen4-35B-A3B with its DFlash2 draft on Apple silicon.

mod legacy;

fn main() -> anyhow::Result<()> {
    legacy::cli::run()
}
