use crate::live::serve_command::ServeCommand;
use crate::parity::local_models_types::LocalModels;

#[test]
fn the_launcher_passes_each_model_directory_as_one_argument_and_keeps_the_engine_default_port() {
    let models: LocalModels = toml::from_str("target = 'my target'\ndraft = 'my draft'").unwrap();
    let command = ServeCommand::command("quatuor", &models, None);
    assert_eq!(command.get_args().collect::<Vec<_>>(), ["serve", "--target", "my target", "--draft", "my draft", "--slots", "16", "--context", "5120"]);
    let alternate = ServeCommand::command("quatuor", &models, Some(9000));
    assert_eq!(&alternate.get_args().collect::<Vec<_>>()[9..], ["--port", "9000"]);
}
