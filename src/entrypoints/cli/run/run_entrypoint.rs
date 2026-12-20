use crate::domain::settings::run_settings_types::RunSettings;
use crate::entrypoints::cli::run::validation::run_schema::RunSchema;

#[derive(clap::Args)]
pub struct RunEntrypoint {
    #[command(flatten)]
    schema: RunSchema,
}

impl RunEntrypoint {
    pub fn into_settings(self) -> RunSettings {
        self.schema.into_settings()
    }
}
