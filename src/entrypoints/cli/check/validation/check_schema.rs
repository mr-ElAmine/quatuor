use std::path::PathBuf;

use crate::domain::settings::check_settings_types::CheckSettings;

#[derive(clap::Args)]
pub struct CheckSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[arg(long, default_value = "tests/fixtures/splash-reference.json")]
    fixtures: PathBuf,
    #[arg(help = "Also generate the greedy continuations with the CPU reference (slow)")]
    #[arg(long)]
    greedy: bool,
}

impl CheckSchema {
    pub fn into_settings(self) -> CheckSettings {
        CheckSettings::new(self.target, self.fixtures, self.greedy)
    }
}
