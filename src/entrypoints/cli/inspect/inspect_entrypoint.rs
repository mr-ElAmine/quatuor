use crate::domain::settings::inspect_settings_types::InspectSettings;
use crate::entrypoints::cli::inspect::validation::inspect_schema::InspectSchema;

#[derive(clap::Args)]
pub struct InspectEntrypoint {
    #[command(flatten)]
    schema: InspectSchema,
}

impl InspectEntrypoint {
    pub fn into_settings(self) -> InspectSettings {
        self.schema.into_settings()
    }
}
