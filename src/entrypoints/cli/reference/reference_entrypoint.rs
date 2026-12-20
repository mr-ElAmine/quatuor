use crate::domain::settings::reference_settings_types::ReferenceSettings;
use crate::entrypoints::cli::reference::validation::reference_schema::ReferenceSchema;

#[derive(clap::Args)]
pub struct ReferenceEntrypoint {
    #[command(flatten)]
    schema: ReferenceSchema,
}

impl ReferenceEntrypoint {
    pub fn into_settings(self) -> ReferenceSettings {
        self.schema.into_settings()
    }
}
