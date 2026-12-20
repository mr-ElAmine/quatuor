use crate::domain::decoding::decoding_constants::DRAFT_VOCAB;
use crate::domain::settings::prompt_settings_types::PromptSettings;
use crate::domain::text::chat_types::Effort;

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum EffortArg {
    Xhigh,
    High,
    Low,
    Off,
}

#[derive(clap::Args)]
pub struct PromptArgs {
    /// Render the text as one user message of the chat format.
    #[arg(long)]
    chat: bool,
    /// The reasoning effort the chat format announces.
    #[arg(long, value_enum, default_value = "off")]
    effort: EffortArg,
    text: String,
}

impl EffortArg {
    pub fn effort(self) -> Effort {
        match self {
            EffortArg::Xhigh => Effort::XHigh,
            EffortArg::High => Effort::High,
            EffortArg::Low => Effort::Low,
            EffortArg::Off => Effort::Off,
        }
    }
}

impl PromptArgs {
    pub fn into_settings(self) -> PromptSettings {
        PromptSettings::new(self.chat, self.effort.effort(), self.text)
    }
}

#[derive(clap::Args)]
pub struct DraftCompression {
    #[arg(help = "The draft's vocabulary head keeps the tokens below this id and the control tokens (0 keeps them all)")]
    #[arg(long, default_value_t = DRAFT_VOCAB)]
    draft_vocab: usize,
    #[arg(help = "Keep the draft's matrices in bf16; by default they become Q8_0 (half the bytes)")]
    #[arg(long)]
    draft_bf16: bool,
}

impl DraftCompression {
    pub fn vocabulary(&self) -> usize {
        self.draft_vocab
    }

    pub fn bf16(&self) -> bool {
        self.draft_bf16
    }
}
