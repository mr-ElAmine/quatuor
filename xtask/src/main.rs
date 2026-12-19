//! The project's own commands: `cargo xtask check` runs every step of `make check`, in order.

mod check;

use clap::Parser;
use clap::Subcommand;

use crate::check::check_command::CheckCommand;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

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
}

fn main() -> Result<(), CheckError> {
    match XtaskSchema::parse().command {
        XtaskCommandSchema::Check => CheckCommand::new(Workspace::locate()?).run(),
    }
}
