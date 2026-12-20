//! The prompt options of the generating commands.

use anyhow::Result;

use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::legacy::legacy_shim::LegacyResult;
use crate::legacy::text::chat::{self, Effort, Message, Role};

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
    pub chat: bool,
    /// The reasoning effort the chat format announces.
    #[arg(long, value_enum, default_value = "off")]
    pub effort: EffortArg,
    pub text: String,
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
    pub fn tokens(&self, tokenizer: &dyn TokenizerServiceInterface) -> Result<Vec<u32>> {
        let effort = self.effort.effort();
        if self.chat { chat::prompt(tokenizer, &[Message::new(Role::User, self.text.clone())], effort) } else { tokenizer.encode(&self.text, true).legacy() }
    }
}
