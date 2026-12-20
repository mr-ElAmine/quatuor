//! quatuor: a local inference engine for Qwen4-35B-A3B with its `DFlash2` draft on Apple silicon.

mod application;
mod configuration;
mod domain;
mod entrypoints;
mod infrastructure;
mod legacy;
#[cfg(test)]
mod test;

use std::process::ExitCode;

use crate::configuration::container::app_container::AppContainer;

fn main() -> ExitCode {
    let container = AppContainer::build();
    AppContainer::exit_code(container.console(), container.legacy().run())
}
