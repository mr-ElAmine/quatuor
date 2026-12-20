use clap::{Parser, Subcommand};

use crate::entrypoints::cli::agree::agree_entrypoint::AgreeEntrypoint;
use crate::entrypoints::cli::bench::bench_entrypoint::BenchEntrypoint;
use crate::entrypoints::cli::check::check_entrypoint::CheckEntrypoint;
use crate::entrypoints::cli::inspect::inspect_entrypoint::InspectEntrypoint;
use crate::entrypoints::cli::lab::lab_entrypoint::LabEntrypoint;
use crate::entrypoints::cli::reference::reference_entrypoint::ReferenceEntrypoint;
use crate::entrypoints::cli::run::run_entrypoint::RunEntrypoint;
use crate::entrypoints::cli::serve::serve_entrypoint::ServeEntrypoint;
use crate::entrypoints::cli::tokenize::tokenize_entrypoint::TokenizeEntrypoint;

#[derive(Parser)]
#[command(name = "quatuor", version, about = "Local inference engine for Qwen4-35B-A3B with DFlash2")]
pub struct CliRootEntrypoint {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Print the metadata and the tensor table of the model files.
    Inspect(InspectEntrypoint),
    /// Run a micro-benchmark of the kernel laboratory.
    Lab(LabEntrypoint),
    /// Print the tokens of a text.
    Tokenize(TokenizeEntrypoint),
    /// Generate greedily with the CPU reference forward pass.
    Reference(ReferenceEntrypoint),
    /// Compare the tokenizer, chat format and reference with another engine's outputs.
    Check(CheckEntrypoint),
    /// Generate greedily with the GPU engine.
    Run(RunEntrypoint),
    /// Measure the decode throughput of the GPU engine with several streams.
    Bench(BenchEntrypoint),
    /// Measure how much a lossy option changes the predictions on a text.
    Agree(AgreeEntrypoint),
    /// Serve an OpenAI-style chat completion API on the loopback interface.
    Serve(ServeEntrypoint),
}

impl CliRootEntrypoint {
    pub fn command() -> Command {
        Self::parse().command
    }

    #[cfg(test)]
    pub fn replay(arguments: Vec<String>) -> Command {
        Self::try_parse_from(arguments).unwrap().command
    }
}
