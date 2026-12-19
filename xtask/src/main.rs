//! The project's own commands: `cargo xtask check` runs every step of `make check`, in order; `cargo xtask parity-live` is gate G2.

mod check;
mod parity;

use clap::Parser;
use clap::Subcommand;

use crate::check::check_command::CheckCommand;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::parity::parity_live_command::ParityLiveCommand;

/// The project's own commands.
#[derive(Parser)]
#[command(name = "xtask")]
struct XtaskSchema {
    #[command(subcommand)]
    command: XtaskCommandSchema,
}

#[derive(Subcommand)]
enum XtaskCommandSchema {
    /// Runs every check of `make check`, in order, and stops at the first failure.
    Check,
    /// Records the scenarios with the release binary and compares each file with V1's recording (G2).
    ParityLive {
        /// The scenarios to run; all seven when none is named.
        scenarios: Vec<String>,
    },
}

fn main() -> Result<(), CheckError> {
    match XtaskSchema::parse().command {
        XtaskCommandSchema::Check => CheckCommand::new(Workspace::locate()?).run(),
        XtaskCommandSchema::ParityLive { scenarios } => ParityLiveCommand::new(Workspace::locate()?, scenarios).run(),
    }
}
