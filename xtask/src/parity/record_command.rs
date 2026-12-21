use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use clap::Args;
use regex::bytes::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench::machine_types::Machine;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::client_types::Client;
use crate::http::server_types::Server;
use crate::parity::local_models_types::LocalModels;
use crate::parity::parity_live_command::ParityLiveCommand;

#[derive(Args)]
pub struct RecordCommand {
    #[arg(long,default_value=ParityLiveCommand::BINARY)]
    binary: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "build/recordings-v1")]
    logs: PathBuf,
    #[arg(long)]
    check_stdout: bool,
    #[arg(long, requires = "draft")]
    target: Option<String>,
    #[arg(long, requires = "target")]
    draft: Option<String>,
    scenarios: Vec<String>,
}

#[derive(Deserialize)]
struct Corpus {
    scenarios: BTreeMap<String, Scenario>,
}
#[derive(Deserialize)]
struct Scenario {
    command: String,
}
#[derive(Serialize, Deserialize)]
struct Message {
    role: String,
    content: String,
}
#[derive(Serialize, Deserialize)]
struct Body {
    messages: Vec<Message>,
    max_tokens: usize,
    stream: bool,
}
#[derive(Serialize, Deserialize)]
struct Exchange {
    request: String,
    body: Body,
    answer: Value,
}

impl RecordCommand {
    pub fn run(&self, workspace: &Workspace) -> Checked {
        let local = match (&self.target, &self.draft) {
            (Some(target), Some(draft)) => LocalModels::new(target.clone(), draft.clone()),
            _ => LocalModels::read(workspace)?,
        };
        let selection = ParityLiveCommand::new(Workspace::locate()?, self.scenarios.clone());
        Self::record(workspace, &selection.selected()?, &local, &self.binary, &self.out, &self.logs, self.check_stdout)
    }

    /// The replay and the recorder use the exact same frozen command descriptions.
    pub(super) fn commands(workspace: &Workspace) -> Checked<BTreeMap<String, String>> {
        let corpus: Corpus = serde_json::from_str(&workspace.read("tests/recordings/v1/summary.trimmed.json")?)?;
        Ok(corpus.scenarios.into_iter().map(|(name, scenario)| (name, scenario.command)).collect())
    }

    pub(super) fn record(workspace: &Workspace, names: &[&str], models: &LocalModels, binary: &Path, output: &Path, logs: &Path, check: bool) -> Checked {
        let commands = Self::commands(workspace)?;
        let binary = workspace.path(binary);
        CheckError::require(binary.is_file(), format!("missing binary {}", binary.display()))?;
        fs::create_dir_all(output)?;
        fs::create_dir_all(logs)?;
        for &name in names {
            Machine::new(workspace).refuse_busy()?;
            let text = commands.get(name).or_fail(|| format!("unknown recording {name}"))?;
            let args = shlex::split(text.split(" ;").next().unwrap_or_default()).or_fail(|| format!("invalid scenario {name}"))?;
            let mut command = Command::new(&binary);
            let record = output.join(format!("{name}.jsonl"));
            for arg in args.iter().skip(1) {
                match arg.as_str() {
                    "<target>" => command.arg(models.target()),
                    "<draft>" => command.arg(models.draft()),
                    "$(cat inputs/prompt-f.txt)" => command.arg(workspace.read("tests/recordings/v1/inputs/prompt-f.txt")?),
                    path if path == format!("{name}.jsonl") => command.arg(&record),
                    value => command.arg(value),
                };
            }
            if record.try_exists()? {
                fs::remove_file(&record)?;
            }
            let log = logs.join(format!("{name}.log"));
            if name == ParityLiveCommand::SERVER_SCENARIO {
                let mut server = Server::start(workspace, &mut command, &log, |_| Ok(()))?;
                let answers = server.monitor(|| Self::answers(workspace), || Ok(()))?;
                fs::write(output.join(format!("{name}.answers.json")), answers)?;
            } else {
                let result = command.stderr(fs::File::create(&log)?).output()?;
                CheckError::require(result.status.success(), format!("{name}: see {}", log.display()))?;
                let file = format!("{}.stdout", name.chars().next().or_fail(|| String::from("empty scenario"))?);
                fs::write(logs.join(&file), &result.stdout)?;
                if check {
                    let expected = fs::read(workspace.path("tests/recordings/v1/answers").join(&file))?;
                    CheckError::require(
                        Self::normalize(name, &result.stdout)? == Self::normalize(name, &expected)?,
                        format!("{name}: stdout differs from V1, see {}", logs.join(&file).display()),
                    )?;
                }
            }
            writeln!(std::io::stdout(), "{name}: {} bytes", record.metadata()?.len())?;
        }
        Ok(())
    }

    fn answers(workspace: &Workspace) -> Checked<Vec<u8>> {
        let client = Client::chat(Server::PORT);
        let path = workspace.path("tests/recordings/v1/answers/g/g-serve-4-slots.answers.json");
        let mut items: Vec<Exchange> = serde_json::from_slice(&fs::read(path)?)?;
        CheckError::require(items.len() == 4, "expected four replay requests")?;
        let mut first = None;
        for item in &mut items {
            for message in &mut item.body.messages {
                if message.role == "assistant" {
                    message.content = first.clone().or_fail(|| String::from("missing first answer"))?;
                }
            }
            let mut answer = client.post(&serde_json::to_value(&item.body)?)?;
            first.get_or_insert_with(|| answer["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_owned());
            let fields = answer.as_object_mut().or_fail(|| String::from("invalid reply"))?;
            fields.remove("id");
            fields.remove("created");
            answer["usage"].as_object_mut().or_fail(|| String::from("missing usage"))?.remove("timings");
            item.answer = answer;
        }
        Self::encode(&items)
    }

    pub(super) fn encode(value: &impl Serialize) -> Checked<Vec<u8>> {
        let mut bytes = Vec::new();
        let style = serde_json::ser::PrettyFormatter::with_indent(b" ");
        value.serialize(&mut serde_json::Serializer::with_formatter(&mut bytes, style))?;
        Ok(bytes)
    }

    pub(super) fn normalize(name: &str, bytes: &[u8]) -> Checked<Vec<u8>> {
        let mut data = bytes.to_vec();
        if name.starts_with(['d', 'e']) {
            for pattern in [
                r"(: +)\d+\.\d( tok/s in all, +)\d+\.\d( per stream;)",
                r"(per cycle: draft )\d+\.\d( ms, verify )\d+\.\d( ms \(GPU )\d+\.\d(, inputs )\d+\.\d(\), commit )\d+\.\d( ms)",
            ] {
                let regex = Regex::new(pattern)?;
                let matched = regex.captures(&data).or_fail(|| format!("unexpected benchmark output for {name}"))?;
                let fixed = matched.iter().skip(1).flatten().map(|m| m.as_bytes().trim_ascii()).collect::<Vec<_>>().join(&b'#');
                let range = matched.get(0).or_fail(|| String::from("empty metric"))?.range();
                data.splice(range, fixed);
            }
        }
        Ok(data)
    }
}
