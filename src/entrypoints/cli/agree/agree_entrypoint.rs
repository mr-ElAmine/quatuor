use crate::domain::app_error::app_error_types::AppError;
use crate::domain::settings::agree_settings_types::AgreeSettings;
use crate::entrypoints::cli::agree::validation::agree_schema::AgreeSchema;

#[derive(clap::Args)]
pub struct AgreeEntrypoint {
    #[command(flatten)]
    schema: AgreeSchema,
}

impl AgreeEntrypoint {
    pub fn into_settings(self) -> Result<AgreeSettings, AppError> {
        self.schema.into_settings()
    }
}
