use std::path::PathBuf;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::settings::agree_settings_types::AgreeSettings;
use crate::entrypoints::cli::agree::agree_error_code::AGREE_ROWS;

#[derive(clap::Args)]
pub struct AgreeSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[arg(help = "The texts to read, one file each")]
    #[arg(long, num_args = 1.., required = true)]
    text: Vec<PathBuf>,
    #[arg(help = "Tokens read from each text, at most")]
    #[arg(long, default_value_t = 1024)]
    tokens: usize,
    #[arg(help = "Rows of each cycle")]
    #[arg(long, default_value_t = 32)]
    rows: usize,
    #[arg(help = "An option under test: the expert kernels in half precision")]
    #[arg(long)]
    half_experts: bool,
    #[arg(help = "An option under test: the dense matrix-tile kernels decode their weights in half")]
    #[arg(long)]
    half_dense: bool,
    #[arg(
        help = "An option under test: the half expert kernels run on matrix tiles from this many rows per cycle. They start at 128 rows otherwise, above what --rows allows"
    )]
    #[arg(long)]
    tile_rows: Option<usize>,
}

impl AgreeSchema {
    pub fn into_settings(self) -> Result<AgreeSettings, AppError> {
        if !(1..=VERIFY_ROWS).contains(&self.rows) {
            return Err(AppError::new(AGREE_ROWS, format!("--rows runs from 1 to {VERIFY_ROWS}")));
        }
        Ok(AgreeSettings::new(self.target, self.text, self.tokens, self.rows, self.half_experts, self.half_dense, self.tile_rows))
    }
}
