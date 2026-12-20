use std::path::PathBuf;

use crate::domain::settings::reference_settings_types::ReferenceSettings;
use crate::entrypoints::cli::prompt::validation::prompt_schema::PromptArgs;

#[derive(clap::Args)]
pub struct ReferenceSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[command(flatten)]
    prompt: PromptArgs,
    #[arg(long, default_value_t = 16)]
    max_tokens: usize,
    #[arg(help = "Print the best candidates of each step")]
    #[arg(long, default_value_t = 0)]
    top: usize,
}

impl ReferenceSchema {
    pub fn into_settings(self) -> ReferenceSettings {
        ReferenceSettings::new(self.target, self.prompt.into_settings(), self.max_tokens, self.top)
    }
}
