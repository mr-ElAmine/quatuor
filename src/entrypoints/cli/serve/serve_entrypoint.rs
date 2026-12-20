use crate::domain::app_error::app_error_types::AppError;
use crate::domain::settings::serve_settings_types::ServeSettings;
use crate::entrypoints::cli::serve::validation::serve_schema::ServeSchema;

#[derive(clap::Args)]
pub struct ServeEntrypoint {
    #[command(flatten)]
    schema: ServeSchema,
}

impl ServeEntrypoint {
    pub fn into_settings(self) -> Result<ServeSettings, AppError> {
        self.schema.into_settings()
    }
}
