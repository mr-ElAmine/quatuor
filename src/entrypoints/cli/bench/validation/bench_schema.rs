use std::path::PathBuf;

use crate::domain::settings::bench_settings_types::BenchSettings;
use crate::domain::settings::bench_settings_types::BenchVariations;
use crate::domain::settings::engine_settings_types::EngineSettings;
use crate::entrypoints::cli::prompt::validation::prompt_schema::DraftCompression;

#[derive(clap::Args)]
pub struct BenchSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[arg(help = "Stream counts to measure: at most 128, or 16 with a draft")]
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,6,8")]
    streams: Vec<usize>,
    #[arg(help = "Tokens each stream generates")]
    #[arg(long, default_value_t = 64)]
    tokens: usize,
    #[arg(help = "After each measure, profile this many more cycles kernel by kernel")]
    #[arg(long, default_value_t = 0)]
    profile: usize,
    #[arg(help = "Append the results to this journal")]
    #[arg(long, default_value = "mesures/journal.jsonl")]
    journal: PathBuf,
    #[arg(
        help = "Run every kernel in float: exact and slower. By default the expert kernels multiply in half precision and the dense matrix kernels decode their weights in half (on code and prose, 97.7 % of the greedy tokens unchanged, KL 0.004 nats)"
    )]
    #[arg(long)]
    exact: bool,
    #[arg(help = "Folder of the DFlash2 draft: decode by speculative decoding, at most 16 streams (a verify cycle holds a draft block of 8 rows for each)")]
    #[arg(long)]
    draft: Option<PathBuf>,
    #[arg(
        help = "Leave out the dispatches whose label contains one of these texts, one measure per item (\"-\" for none): what they cost (the generated tokens are then wrong)"
    )]
    #[arg(long, value_delimiter = ',')]
    skip: Vec<SkipLabels>,
    #[command(flatten)]
    compression: DraftCompression,
    #[arg(
        help = "With a draft: verify only the leading drafted tokens whose probabilities, multiplied, stay at least each of these values (0 verifies all 7); by default, the one of `draft::default_threshold` for each stream count"
    )]
    #[arg(long, value_delimiter = ',')]
    threshold: Vec<f32>,
    #[arg(help = "An option under test: the half expert kernels run on matrix tiles from this many rows per cycle (128 otherwise)")]
    #[arg(long)]
    tile_rows: Option<usize>,
    #[arg(help = "Record every GPU event into this file, one JSON line each")]
    #[arg(long)]
    record: Option<PathBuf>,
}

#[derive(Clone)]
struct SkipLabels {
    text: String,
    labels: Vec<String>,
}

#[derive(clap::Parser)]
#[command(disable_help_flag = true)]
struct Labels {
    #[arg(value_delimiter = '|', allow_hyphen_values = true)]
    values: Vec<String>,
}

impl std::str::FromStr for SkipLabels {
    type Err = clap::Error;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        use clap::Parser;
        let labels = if text == "-" { Vec::new() } else { Labels::try_parse_from(["skip", text])?.values };
        Ok(Self { text: text.to_owned(), labels })
    }
}

impl BenchSchema {
    pub fn into_settings(self) -> BenchSettings {
        BenchSettings::new(
            self.streams,
            self.tokens,
            self.profile,
            self.journal,
            BenchVariations::new(self.skip.into_iter().map(|s| (s.text, s.labels)).collect(), self.threshold, self.tile_rows),
            EngineSettings::new(self.target, self.record, self.draft, self.compression.vocabulary(), self.compression.bf16(), self.exact),
        )
    }
}
