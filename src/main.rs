//! quatuor: a local inference engine for Qwen4-35B-A3B with its `DFlash2` draft on Apple silicon.

mod legacy;

fn main() -> Result<(), impl std::fmt::Debug> {
    legacy::cli::run()
}
