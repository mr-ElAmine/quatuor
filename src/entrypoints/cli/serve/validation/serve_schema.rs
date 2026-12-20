use std::path::PathBuf;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::{DRAFT_VOCAB, VERIFY_ROWS};
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::settings::serve_settings_types::ServeSettings;
use crate::domain::settings::serve_settings_types::ServerSettings;
use crate::entrypoints::cli::prompt::validation::prompt_schema::EffortArg;
use crate::entrypoints::cli::serve::serve_error_code::SERVE_SLOTS;

#[derive(clap::Args)]
pub struct ServeSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[arg(help = "Folder of the DFlash2 draft")]
    #[arg(long)]
    draft: PathBuf,
    #[arg(help = "Port on 127.0.0.1; the server listens on the loopback interface only")]
    #[arg(long, default_value_t = 8088)]
    port: u16,
    #[arg(help = "Streams served at once, at most 16: a verify cycle holds a draft block of 8 rows for each (VERIFY_ROWS)")]
    #[arg(long, default_value_t = 6)]
    slots: usize,
    #[arg(
        help = "Positions of each stream, prompt and answer. Past 2048, the QSA layers attend sparsely through the indexer, and the context is a multiple of 4"
    )]
    #[arg(long, default_value_t = 2048)]
    context: usize,
    #[arg(help = "Tokens of an answer whose request gives no limit")]
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    #[arg(help = "The reasoning effort of requests that name none")]
    #[arg(long, value_enum, default_value = "off")]
    effort: EffortArg,
    #[arg(
        help = "Verify only the leading drafted tokens whose probabilities, multiplied, stay above this; by default, the one of `draft::default_threshold` for the streams of each cycle"
    )]
    #[arg(long)]
    threshold: Option<f32>,
    #[arg(help = "The draft's vocabulary head keeps the tokens below this id and the control tokens")]
    #[arg(long, default_value_t = DRAFT_VOCAB)]
    draft_vocab: usize,
    #[arg(help = "Keep the draft's matrices in bf16; by default they become Q8_0 (half the bytes)")]
    #[arg(long)]
    draft_bf16: bool,
    #[arg(help = "Run every kernel in float: exact and slower")]
    #[arg(long)]
    exact: bool,
    #[arg(help = "Record every GPU event into this file, one JSON line each")]
    #[arg(long)]
    record: Option<PathBuf>,
}

impl ServeSchema {
    pub fn into_settings(self) -> Result<ServeSettings, AppError> {
        if !(1..=VERIFY_ROWS / D_BLOCK).contains(&self.slots) {
            return Err(AppError::new(SERVE_SLOTS, format!("--slots runs from 1 to {}", VERIFY_ROWS / D_BLOCK)));
        }
        Ok(ServeSettings::new(
            self.target,
            self.draft,
            self.draft_vocab,
            self.draft_bf16,
            self.exact,
            self.record,
            ServerSettings::new(self.port, self.max_tokens, self.effort.effort(), self.slots, self.context, self.threshold),
        ))
    }
}
