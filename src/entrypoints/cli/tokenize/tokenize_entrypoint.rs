use crate::domain::settings::tokenize_settings_types::TokenizeSettings;
use crate::entrypoints::cli::tokenize::validation::tokenize_schema::TokenizeSchema;

#[derive(clap::Args)]
pub struct TokenizeEntrypoint {
    #[command(flatten)]
    schema: TokenizeSchema,
}

impl TokenizeEntrypoint {
    pub fn into_settings(self) -> TokenizeSettings {
        self.schema.into_settings()
    }
}
