use crate::domain::settings::check_settings_types::CheckSettings;
use crate::entrypoints::cli::check::validation::check_schema::CheckSchema;

#[derive(clap::Args)]
pub struct CheckEntrypoint {
    #[command(flatten)]
    schema: CheckSchema,
}

impl CheckEntrypoint {
    pub fn into_settings(self) -> CheckSettings {
        self.schema.into_settings()
    }
}
