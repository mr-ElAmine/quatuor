//! `quatuor reference`: greedy generation with the CPU reference forward pass.

use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;

use crate::entrypoints::cli::prompt::validation::prompt_schema::PromptArgs;

use crate::application::services::model::reference::reference_model_service::ReferenceModelService;
use crate::configuration::container::app_container::AppContainer;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    #[command(flatten)]
    prompt: PromptArgs,
    #[arg(long, default_value_t = 16)]
    max_tokens: usize,
    /// Print the best candidates of each step.
    #[arg(long, default_value_t = 0)]
    top: usize,
}

pub fn run(args: Args, shim: &LegacyShim) -> Result<()> {
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
    let prompt = ChatTemplateService::tokens(&tokenizer, &args.prompt.into_settings()).legacy()?;
    eprintln!("prompt: {} tokens", prompt.len());
    let mut model = ReferenceModelService::new(gguf.file(), shim.parallel(), Vec::new());
    let stops = [tokenizer.eos(), ChatTemplateService::token(&tokenizer, "<|endoftext|>").legacy()?];
    let started = Instant::now();
    let mut last = started;
    let mut steps = Vec::new();
    let tokens = ReferenceModelService::greedy(&mut model, &prompt, args.max_tokens, &stops, |token, logits| {
        let now = Instant::now();
        steps.push(now.duration_since(last).as_secs_f64());
        last = now;
        if args.top > 0 {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.select_nth_unstable_by(args.top, |&a, &b| logits[b].total_cmp(&logits[a]));
            order.truncate(args.top);
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let best: Vec<String> =
                order.iter().map(|&i| format!("{:?} {:.3}", String::from_utf8_lossy(&tokenizer.decode(&[i as u32], true)), logits[i])).collect();
            eprintln!("[{token}] {}", best.join(" | "));
        } else {
            print!("{}", String::from_utf8_lossy(&tokenizer.decode(&[token], true)));
            drop(std::io::stdout().flush());
        }
    })
    .legacy()?;
    println!();
    println!("{}", serde_json::to_string(&tokens)?);
    eprintln!(
        "prompt {:.1} s, then {:.2} s per token",
        steps.first().copied().unwrap_or(0.0),
        steps.iter().skip(1).sum::<f64>() / (steps.len().max(2) - 1) as f64
    );
    Ok(())
}
