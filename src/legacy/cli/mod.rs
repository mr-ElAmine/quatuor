//! Command line entry points.

mod agree;
mod bench;
mod check;
mod inspect;
mod lab;
mod reference;
mod run;
mod serve;
#[cfg(test)]
mod test;
mod tokenize;
mod tools;

use crate::entrypoints::cli::agree::agree_entrypoint::AgreeEntrypoint;
use crate::entrypoints::cli::bench::bench_entrypoint::BenchEntrypoint;
use crate::entrypoints::cli::check::check_entrypoint::CheckEntrypoint;
use crate::entrypoints::cli::inspect::inspect_entrypoint::InspectEntrypoint;
use crate::entrypoints::cli::lab::lab_entrypoint::LabEntrypoint;
use crate::entrypoints::cli::reference::reference_entrypoint::ReferenceEntrypoint;
use crate::entrypoints::cli::run::run_entrypoint::RunEntrypoint;
use crate::entrypoints::cli::serve::serve_entrypoint::ServeEntrypoint;
use crate::entrypoints::cli::tokenize::tokenize_entrypoint::TokenizeEntrypoint;
use anyhow::Result;
use clap::{Parser, Subcommand};

use crate::legacy::legacy_shim::LegacyShim;

#[derive(Parser)]
#[command(name = "quatuor", version, about = "Local inference engine for Qwen4-35B-A3B with DFlash2")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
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

pub fn run(shim: &LegacyShim) -> Result<()> {
    match Cli::parse().command {
        Command::Inspect(args) => inspect::run(args, shim),
        Command::Lab(args) => lab::run(args, shim),
        Command::Tokenize(args) => tokenize::run(args, shim),
        Command::Reference(args) => reference::run(args, shim),
        Command::Check(args) => check::run(args, shim),
        Command::Run(args) => run::run(args, shim),
        Command::Bench(args) => bench::run(args, shim),
        Command::Agree(args) => agree::run(args, shim),
        Command::Serve(args) => serve::run(args, shim),
    }
}
