//! The project's own commands: `cargo xtask check` runs every step of `make check`, in order; `cargo xtask live` runs the
//! live tests and `cargo xtask manifests` the manifest generators; `cargo xtask parity-live` is gate G2, `cargo xtask logits` gate G3, `cargo xtask bench-ab` gate G6 and
//! `cargo xtask kernels-ir` gate G7.

mod bench;
mod check;
mod kernels;
mod live;
mod parity;

use clap::Parser;
use clap::Subcommand;

use crate::bench::bench_ab_command::BenchAbCommand;
use crate::check::check_command::CheckCommand;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::kernels::kernels_ir_command::KernelsIrCommand;
use crate::live::live_command::LiveCommand;
use crate::live::manifests_command::ManifestsCommand;
use crate::parity::logits_command::LogitsCommand;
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
    /// Runs every `#[ignore]` test (the real GPU and the real models) on one test thread; refused while a `quatuor`
    /// process runs.
    Live,
    /// Writes tests/model/target.manifest.json and draft.manifest.json from the models of local.toml, then checks them.
    Manifests,
    /// Plays the wire corpus against two local servers.
    HttpParity,
    /// Compare the command-line diagnostics, including V1's exit codes and error reports (G4).
    CliParity,
    /// Records the scenarios with the release binary and compares each file with V1's recording (G2).
    ParityLive {
        /// The scenarios to run; all seven when none is named.
        scenarios: Vec<String>,
    },
    /// Runs `lab top --dump` on the three V1 texts in both modes and compares the sha256 of each output with V1's (G3).
    Logits {
        /// The binary to run, from the root.
        #[arg(long, default_value = ParityLiveCommand::BINARY)]
        binary: String,
    },
    /// Runs `bench` with V1's binary and the release binary in turn, AB then BA, and compares their median throughputs
    /// (G6).
    BenchAb {
        /// The quick form: streams 1 and 8, 4 pairs (6 near the limit); otherwise streams 1, 4, 8 and 16, 6 pairs (10).
        #[arg(long)]
        quick: bool,
        /// Runs V1's binary on both sides, to measure the noise of the machine.
        #[arg(long)]
        control: bool,
        /// Run the paired 16-client workload three times per binary (G8).
        #[arg(long, conflicts_with = "quick")]
        load: bool,
        /// The release binary of the step to compare.
        #[arg(long, default_value = ParityLiveCommand::BINARY)]
        binary: String,
    },
    /// Compares the normalized IR of every kernel with the V1 reference (G7).
    KernelsIr {
        /// The kernel folder to check, from the root.
        #[arg(long, default_value = "kernels")]
        kernels: String,
    },
}

fn main() -> Result<(), CheckError> {
    match XtaskSchema::parse().command {
        XtaskCommandSchema::HttpParity => ParityLiveCommand::http(&Workspace::locate()?),
        XtaskCommandSchema::CliParity => ParityLiveCommand::cli(&Workspace::locate()?),
        XtaskCommandSchema::Check => CheckCommand::new(Workspace::locate()?).run(),
        XtaskCommandSchema::Live => LiveCommand::new(Workspace::locate()?).run(),
        XtaskCommandSchema::Manifests => ManifestsCommand::new(Workspace::locate()?).run(),
        XtaskCommandSchema::ParityLive { scenarios } => ParityLiveCommand::new(Workspace::locate()?, scenarios).run(),
        XtaskCommandSchema::Logits { binary } => LogitsCommand::new(Workspace::locate()?, binary).run(),
        XtaskCommandSchema::BenchAb { quick, control, binary, load } => {
            let cmd = BenchAbCommand::new(Workspace::locate()?, quick, control, binary);
            if load { cmd.load() } else { cmd.run() }
        }
        XtaskCommandSchema::KernelsIr { kernels } => KernelsIrCommand::new(Workspace::locate()?, kernels).run(),
    }
}
