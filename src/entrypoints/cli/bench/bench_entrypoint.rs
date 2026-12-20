use crate::domain::settings::bench_settings_types::BenchSettings;
use crate::entrypoints::cli::bench::validation::bench_schema::BenchSchema;

#[derive(clap::Args)]
pub struct BenchEntrypoint {
    #[command(flatten)]
    schema: BenchSchema,
}

impl BenchEntrypoint {
    pub fn into_settings(self) -> BenchSettings {
        self.schema.into_settings()
    }
}
