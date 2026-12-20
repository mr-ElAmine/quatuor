//! `quatuor check`: compare the tokenizer, the chat format and the CPU reference with the
//! outputs of another engine (tools/splash_reference.py).

use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::application::services::model::reference::reference_model_service::ReferenceModelService;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::text::chat_types::{Effort, Message, Role};
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    #[arg(long, default_value = "tests/fixtures/splash-reference.json")]
    fixtures: PathBuf,
    /// Also generate the greedy continuations with the CPU reference (slow).
    #[arg(long)]
    greedy: bool,
}

pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
    let fixtures: Value = serde_json::from_slice(&std::fs::read(&args.fixtures)?)?;

    let mut failures = 0;
    for case in fixtures["tokenize"].as_array().context("tokenize cases")? {
        let text = case["text"].as_str().context("text")?;
        let expected: Vec<u32> = serde_json::from_value(case["tokens"].clone())?;
        let ours = tokenizer.encode(text, true).legacy()?;
        if ours != expected {
            failures += 1;
            println!("tokenize {text:?}\n  expected {expected:?}\n  ours     {ours:?}");
        }
    }
    println!("tokenize: {failures} differences");

    let mut template_failures = 0;
    for case in fixtures["templates"].as_array().context("template cases")? {
        let rendered = case["rendered"]["prompt"].as_str().context("rendered prompt")?;
        let effort = match case["reasoning_effort"].as_str() {
            Some("off") => Effort::Off,
            Some("low") => Effort::Low,
            Some("xhigh") => Effort::XHigh,
            _ => Effort::High,
        };
        let messages: Vec<Message> = case["messages"]
            .as_array()
            .context("messages")?
            .iter()
            .map(|m| {
                let role = match m["role"].as_str() {
                    Some("system") => Role::System,
                    Some("assistant") => Role::Assistant,
                    Some("tool") => Role::Tool,
                    _ => Role::User,
                };
                Message::new(role, m["content"].as_str().unwrap_or_default())
            })
            .collect();
        let ours = ChatTemplateService::prompt(&tokenizer, &messages, effort).legacy()?;
        let expected = tokenizer.encode(rendered, true).legacy()?;
        if ours != expected {
            template_failures += 1;
            println!("template {rendered:?}\n  ours {:?}", String::from_utf8_lossy(&tokenizer.decode(&ours, true)));
        }
    }
    println!("templates: {template_failures} differences");

    if args.greedy {
        for case in fixtures["greedy"].as_array().context("greedy cases")? {
            let prompt = case["prompt"].as_str().context("prompt")?;
            let expected = case["text"].as_str().context("text")?;
            let tokens = tokenizer.encode(prompt, true).legacy()?;
            let mut model = ReferenceModelService::new(gguf.file(), shim.parallel(), Vec::new());
            let out = ReferenceModelService::greedy(&mut model, &tokens, 40, &[], |_, _| {}).legacy()?;
            let text = String::from_utf8_lossy(&tokenizer.decode(&out, true)).into_owned();
            let same = text.chars().zip(expected.chars()).take_while(|(a, b)| a == b).count();
            println!(
                "greedy {prompt:?}: {} of {} characters agree{}",
                same,
                expected.chars().count(),
                if text == expected { " (identical)".to_owned() } else { format!("\n  splash {expected:?}\n  ours   {text:?}") }
            );
        }
    }
    Ok(())
}
