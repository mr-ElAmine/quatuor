use crate::domain::settings::lab_settings_types::LabSettings;
use crate::entrypoints::cli::lab::validation::lab_schema::LabSchema;

#[derive(clap::Args)]
pub struct LabEntrypoint {
    #[command(flatten)]
    schema: LabSchema,
}

impl LabEntrypoint {
    pub fn into_settings(self) -> LabSettings {
        self.schema.into_settings()
    }
}
