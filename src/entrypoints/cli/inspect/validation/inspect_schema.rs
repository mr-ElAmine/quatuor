use std::path::PathBuf;

use crate::domain::settings::inspect_settings_types::InspectSettings;

#[derive(clap::Args)]
pub struct InspectSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: Option<PathBuf>,
    #[arg(help = "The draft `model.safetensors`")]
    #[arg(long)]
    draft: Option<PathBuf>,
    #[arg(help = "Print the first values of this tensor, dequantized")]
    #[arg(long)]
    peek: Option<String>,
    #[arg(help = "Row to read with `--peek`")]
    #[arg(long, default_value_t = 0)]
    row: usize,
}

impl InspectSchema {
    pub fn into_settings(self) -> InspectSettings {
        InspectSettings::new(self.target, self.draft, self.peek, self.row)
    }
}
