use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::application::services::model::reference::reference_model_service::ReferenceModelService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::application::usecases::check::validation::fixtures_schema::FixturesSchema;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::settings::check_settings_types::CheckSettings;

pub struct CheckUseCase<'a> {
    settings: CheckSettings,
    models: ModelAccessService<'a>,

    parallel: &'a dyn ParallelServiceInterface,
}

impl<'a> CheckUseCase<'a> {
    pub fn new(settings: CheckSettings, models: ModelAccessService<'a>, parallel: &'a dyn ParallelServiceInterface) -> Self {
        Self { settings, models, parallel }
    }

    pub fn execute(&self, console: &dyn ConsoleServiceInterface) -> Result<(), AppError> {
        let args = &self.settings;

        let (gguf, tokenizer) = self.models.open(args.target())?;
        let fixtures = FixturesSchema::parse(&self.models.read(args.fixtures())?)?;
        let mut failures = 0;
        for case in fixtures.tokenize()? {
            let (text, expected) = case?;
            let ours = tokenizer.encode(text, true)?;
            if ours != expected {
                failures += 1;
                console.out_line(&format!("tokenize {text:?}\n  expected {expected:?}\n  ours     {ours:?}"))?;
            }
        }
        console.out_line(&format!("tokenize: {failures} differences"))?;

        let mut template_failures = 0;
        for case in fixtures.templates()? {
            let (rendered, effort, messages) = case?;
            let ours = ChatTemplateService::prompt(&tokenizer, &messages, effort)?;
            let expected = tokenizer.encode(rendered, true)?;
            if ours != expected {
                template_failures += 1;
                console.out_line(&format!("template {rendered:?}\n  ours {:?}", String::from_utf8_lossy(&tokenizer.decode(&ours, true))))?;
            }
        }
        console.out_line(&format!("templates: {template_failures} differences"))?;

        if args.greedy() {
            for case in fixtures.greedy()? {
                let (prompt, expected) = case?;
                let tokens = tokenizer.encode(prompt, true)?;
                let mut model = ReferenceModelService::new(&gguf, self.parallel, Vec::new());
                let out = ReferenceModelService::greedy(&mut model, &tokens, 40, &[], |_, _| Ok(()))?;
                let text = String::from_utf8_lossy(&tokenizer.decode(&out, true)).into_owned();
                let same = text.chars().zip(expected.chars()).take_while(|(a, b)| a == b).count();
                console.out_line(&format!(
                    "greedy {prompt:?}: {} of {} characters agree{}",
                    same,
                    expected.chars().count(),
                    if text == expected { " (identical)".to_owned() } else { format!("\n  splash {expected:?}\n  ours   {text:?}") }
                ))?;
            }
        }
        Ok(())
    }
}
