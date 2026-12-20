//! `quatuor tokenize`: the tokens of a text, or of a one-message conversation.

use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::legacy::legacy_shim::LegacyResult;
use std::path::PathBuf;

use anyhow::Result;

use crate::configuration::container::app_container::AppContainer;
use crate::domain::text::chat_types::{Effort, Message, Role};
use crate::legacy::legacy_shim::LegacyShim;
use crate::legacy::model::target_file::Gguf;

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    /// Read the strings of control tokens in the text as those tokens.
    #[arg(long)]
    special: bool,
    /// Render the text as one user message of the chat format.
    #[arg(long)]
    chat: bool,
    text: String,
}

pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
    let tokens = if args.chat {
        ChatTemplateService::prompt(&tokenizer, &[Message::new(Role::User, args.text.clone())], Effort::default()).legacy()?
    } else {
        tokenizer.encode(&args.text, args.special).legacy()?
    };
    println!("{}", serde_json::to_string(&tokens)?);
    let pieces: Vec<String> = tokens.iter().map(|&t| String::from_utf8_lossy(&tokenizer.decode(&[t], true)).into_owned()).collect();
    println!("{}", serde_json::to_string(&pieces)?);
    Ok(())
}
