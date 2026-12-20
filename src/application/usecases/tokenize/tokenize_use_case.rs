use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::application::usecases::validation::output_schema::OutputSchema;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::settings::tokenize_settings_types::TokenizeSettings;
use crate::domain::text::chat_types::{Effort, Message, Role};

pub struct TokenizeUseCase<'a> {
    settings: TokenizeSettings,
    models: ModelAccessService<'a>,
}

impl<'a> TokenizeUseCase<'a> {
    pub fn new(settings: TokenizeSettings, models: ModelAccessService<'a>) -> Self {
        Self { settings, models }
    }

    pub fn execute(&self, console: &dyn ConsoleServiceInterface) -> Result<(), AppError> {
        let args = &self.settings;

        let (_file, tokenizer) = self.models.open(args.target())?;
        let tokens = if args.chat() {
            ChatTemplateService::prompt(&tokenizer, &[Message::new(Role::User, args.text())], Effort::default())?
        } else {
            tokenizer.encode(args.text(), args.special())?
        };
        console.out_line(&OutputSchema::json(&tokens)?)?;
        let pieces: Vec<String> = tokens.iter().map(|&t| String::from_utf8_lossy(&tokenizer.decode(&[t], true)).into_owned()).collect();
        console.out_line(&OutputSchema::json(&pieces)?)?;
        Ok(())
    }
}
