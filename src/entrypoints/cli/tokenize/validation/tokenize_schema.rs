use std::path::PathBuf;

use crate::domain::settings::tokenize_settings_types::TokenizeSettings;

#[derive(clap::Args)]
pub struct TokenizeSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[arg(help = "Read the strings of control tokens in the text as those tokens")]
    #[arg(long)]
    special: bool,
    #[arg(help = "Render the text as one user message of the chat format")]
    #[arg(long)]
    chat: bool,
    text: String,
}

impl TokenizeSchema {
    pub fn into_settings(self) -> TokenizeSettings {
        TokenizeSettings::new(self.target, self.special, self.chat, self.text)
    }
}
