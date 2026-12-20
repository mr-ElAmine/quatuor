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

use crate::entrypoints::cli::bench::bench_entrypoint::BenchEntrypoint;
use crate::entrypoints::cli::run::run_entrypoint::RunEntrypoint;
use crate::entrypoints::cli::serve::serve_entrypoint::ServeEntrypoint;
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
    Inspect(inspect::Args),
    /// Run a micro-benchmark of the kernel laboratory.
    Lab(lab::Args),
    /// Print the tokens of a text.
    Tokenize(tokenize::Args),
    /// Generate greedily with the CPU reference forward pass.
    Reference(reference::Args),
    /// Compare the tokenizer, chat format and reference with another engine's outputs.
    Check(check::Args),
    /// Generate greedily with the GPU engine.
    Run(RunEntrypoint),
    /// Measure the decode throughput of the GPU engine with several streams.
    Bench(BenchEntrypoint),
    /// Measure how much a lossy option changes the predictions on a text.
    Agree(agree::Args),
    /// Serve an OpenAI-style chat completion API on the loopback interface.
    Serve(ServeEntrypoint),
}

pub fn run(shim: &LegacyShim) -> Result<()> {
    match Cli::parse().command {
        Command::Inspect(args) => inspect::run(&args, shim),
        Command::Lab(args) => lab::run(&args, shim),
        Command::Tokenize(args) => tokenize::run(&args, shim),
        Command::Reference(args) => reference::run(args, shim),
        Command::Check(args) => check::run(&args, shim),
        Command::Run(args) => run::run(args, shim),
        Command::Bench(args) => bench::run(args, shim),
        Command::Agree(args) => agree::run(&args, shim),
        Command::Serve(args) => serve::run(args, shim),
    }
}
