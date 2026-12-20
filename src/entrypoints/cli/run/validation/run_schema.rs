use std::path::PathBuf;

use crate::domain::settings::engine_settings_types::EngineSettings;
use crate::domain::settings::run_settings_types::RunChecks;
use crate::domain::settings::run_settings_types::RunSettings;
use crate::entrypoints::cli::prompt::validation::prompt_schema::DraftCompression;
use crate::entrypoints::cli::prompt::validation::prompt_schema::PromptArgs;

#[derive(clap::Args)]
pub struct RunSchema {
    #[arg(help = "Folder of the target GGUF shards")]
    #[arg(long)]
    target: PathBuf,
    #[command(flatten)]
    prompt: PromptArgs,
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    #[arg(help = "Positions of the stream's KV cache")]
    #[arg(long, default_value_t = 2048)]
    context: usize,
    #[command(flatten)]
    diagnostics: Diagnostics,
    #[arg(
        help = "Run every kernel in float: exact and slower. By default the expert kernels multiply in half precision and the dense matrix kernels decode their weights in half (on code and prose, 97.7 % of the greedy tokens unchanged, KL 0.004 nats)"
    )]
    #[arg(long)]
    exact: bool,
    #[arg(help = "Folder of the DFlash2 draft: generate by speculative decoding, its blocks verified by the target")]
    #[arg(long)]
    draft: Option<PathBuf>,
    #[command(flatten)]
    compression: DraftCompression,
    #[arg(
        help = "With a draft: verify only the leading drafted tokens whose probabilities, multiplied, stay at least this value (0 verifies all 7); by default, the one of `draft::default_threshold` for one stream"
    )]
    #[arg(long)]
    threshold: Option<f32>,
    #[arg(
        help = "Then generate again, verifying drafts of 7 tokens taken from the first generation, one of them made wrong in most cycles: the text must stay the same. Runs every kernel in float, as --exact"
    )]
    #[arg(long)]
    verify_test: bool,
    #[arg(help = "Lengths of the drafts of the verify test, in turn")]
    #[arg(long, value_delimiter = ',', default_value = "0,1,2,3,4,5,6,7")]
    verify_lengths: Vec<usize>,
    #[arg(help = "Record every GPU event into this file, one JSON line each")]
    #[arg(long)]
    record: Option<PathBuf>,
}

#[derive(clap::Args)]
struct Diagnostics {
    #[arg(help = "Compare each layer of the prompt's last row, the final hidden state and the greedy tokens with the CPU reference")]
    #[arg(long)]
    check: bool,
    #[arg(help = "After the generation, profile this many more cycles kernel by kernel")]
    #[arg(long, default_value_t = 0)]
    profile: usize,
    #[arg(help = "Profile the prompt's cycles kernel by kernel, from the second (the first loads the weights' pages)")]
    #[arg(long)]
    profile_prompt: bool,
    #[arg(help = "Count the distinct experts of runs of consecutive tokens, in the prompt and in the generated text, against independent random choices")]
    #[arg(long)]
    routes: bool,
}

impl RunSchema {
    pub fn into_settings(self) -> RunSettings {
        RunSettings::new(
            self.prompt.into_settings(),
            self.max_tokens,
            self.context,
            self.threshold,
            RunChecks::new(
                self.diagnostics.check,
                self.diagnostics.profile,
                self.diagnostics.profile_prompt,
                self.diagnostics.routes,
                self.verify_test.then_some(self.verify_lengths),
            ),
            EngineSettings::new(self.target, self.record, self.draft, self.compression.vocabulary(), self.compression.bf16(), self.exact),
        )
    }
}
