//! The project's own commands: `cargo xtask check` runs every step of `make check`, in order; `cargo xtask live` runs the
//! live tests and `cargo xtask manifests` the manifest generators; `cargo xtask parity-live` is gate G2, `cargo xtask logits` gate G3, `cargo xtask bench-ab` gate G6 and
//! `cargo xtask kernels-ir` gate G7.

mod bench;
mod check;
mod http;
mod kernels;
mod live;
mod parity;

use clap::Parser;
use clap::Subcommand;

use crate::bench::bench_ab_command::BenchAbCommand;
use crate::bench::steady_command::SteadyCommand;
use crate::check::check_command::CheckCommand;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::http::client_command::ClientCommand;
use crate::http::load_command::LoadCommand;
use crate::http::tools_command::ToolsCommand;
use crate::http::wire_command::WireCommand;
use crate::kernels::kernels_ir_command::KernelsIrCommand;
use crate::kernels::quant_tables_command::QuantTablesCommand;
use crate::live::live_command::LiveCommand;
use crate::live::manifests_command::ManifestsCommand;
use crate::live::serve_command::ServeCommand;
use crate::parity::cli_command::CliCommand;
use crate::parity::logits_command::LogitsCommand;
use crate::parity::parity_live_command::ParityLiveCommand;
use crate::parity::record_command::RecordCommand;
use crate::parity::splash_command::SplashCommand;
use crate::parity::summary_command::SummaryCommand;
use std::path::PathBuf;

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
    /// Serve the models in local.toml with 16 slots and memory pressure monitoring.
    Serve {
        /// Override the engine's default port.
        #[arg(long)]
        port: Option<u16>,
        #[arg(long, default_value = ParityLiveCommand::BINARY)]
        binary: String,
    },
    /// Measure 16 resident streams after a discarded warm-up.
    Bench {
        #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u16).range(1..))]
        runs: u16,
        #[arg(long)]
        utility: bool,
        #[arg(long, default_value = ParityLiveCommand::BINARY)]
        binary: String,
    },
    /// Runs every `#[ignore]` test (the real GPU and the real models) on one test thread; refused while a `quatuor`
    /// process runs.
    Live,
    /// Writes tests/model/target.manifest.json and draft.manifest.json from the models of local.toml, then checks them.
    Manifests,
    /// Plays the wire corpus against two local servers.
    HttpParity,
    /// Record the frozen scenarios to a new directory.
    Record(RecordCommand),
    /// Generate the Rust and Metal tables from ggml-common.h.
    QuantTables {
        source: PathBuf,
        #[arg(long, default_value = ".")]
        out: PathBuf,
    },
    /// Summarize the frozen traces and optionally compare a second recording.
    Summarize(SummaryCommand),
    /// Recover the weight bindings of the frozen traces.
    WeightBinds { folder: PathBuf, output: PathBuf },
    /// Regenerate fixture outputs against a local Splash server.
    SplashReference { port: u16, output: PathBuf },
    /// Measure one or more binaries using the frozen 16-client corpus.
    Load(LoadCommand),
    /// Send concurrent chat requests to a running server.
    Client(ClientCommand),
    /// Play the HTTP corpus, then test `OpenAI` function calls in JSON and SSE.
    TestTools {
        #[arg(long, default_value=ParityLiveCommand::BINARY)]
        binary: String,
    },
    /// Compare the command-line diagnostics, including V1's exit codes and error reports (G4).
    CliParity {
        #[arg(long)]
        goldens_only: bool,
    },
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
        XtaskCommandSchema::Load(args) => args.run(&Workspace::locate()?),
        XtaskCommandSchema::Client(args) => {
            use std::io::Write;
            let row = args.run(&Workspace::locate()?)?;
            writeln!(std::io::stdout(), "{row}")?;
            Ok(())
        }
        XtaskCommandSchema::SplashReference { port, output } => SplashCommand::run(&Workspace::locate()?, port, &output),
        XtaskCommandSchema::Record(args) => args.run(&Workspace::locate()?),
        XtaskCommandSchema::HttpParity => WireCommand::run(&Workspace::locate()?),
        XtaskCommandSchema::TestTools { binary } => ToolsCommand::run(&Workspace::locate()?, &binary),
        XtaskCommandSchema::CliParity { goldens_only } => CliCommand::run(&Workspace::locate()?, goldens_only),
        XtaskCommandSchema::Check => CheckCommand::new(Workspace::locate()?).run(),
        XtaskCommandSchema::Serve { port, binary } => ServeCommand::run(&Workspace::locate()?, &binary, port),
        XtaskCommandSchema::Bench { runs, utility, binary } => SteadyCommand::run(&Workspace::locate()?, &binary, runs, utility),
        XtaskCommandSchema::QuantTables { source, out } => QuantTablesCommand::run(&Workspace::locate()?, &source, &out),
        XtaskCommandSchema::Summarize(args) => args.run(&Workspace::locate()?),
        XtaskCommandSchema::WeightBinds { folder, output } => SummaryCommand::weights(&folder, &output),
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
