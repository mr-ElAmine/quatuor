use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use clap::Args;
use serde_json::{Value, json};
use tempfile::Builder;

use crate::bench::bench_point_types::BenchSide;
use crate::bench::machine_types::Machine;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::client_command::ClientCommand;
use crate::http::metrics_types::Metrics;
use crate::http::server_types::Server;
use crate::parity::local_models_types::LocalModels;
use crate::parity::parity_live_command::ParityLiveCommand;

#[derive(Args, Default)]
pub(super) struct Launch {
    /// Space client starts by 40 ms.
    #[arg(long, conflicts_with = "together")]
    pub(super) ordered: bool,
    #[arg(long)]
    pub(super) together: bool,
    #[arg(long)]
    pub(super) agent_ids: bool,
}

#[derive(Args, Default)]
pub struct LoadCommand {
    #[command(flatten)]
    launch: Launch,
    #[arg(long)]
    utility: bool,
    #[arg(long)]
    memory: bool,
    #[arg(long)]
    rewind: bool,
    #[arg(long)]
    reference: Option<PathBuf>,
    #[arg(long, requires = "ordered", conflicts_with = "agent_ids")]
    ordered_by_length: Option<PathBuf>,
    #[arg(default_value=ParityLiveCommand::BINARY)]
    binaries: Vec<String>,
}

struct Trial<'a> {
    workspace: &'a Workspace,
    binary: &'a str,
    folder: &'a Path,
    paths: &'a [PathBuf],
    orders: &'a BTreeMap<usize, Vec<usize>>,
    options: &'a LoadCommand,
    probes: bool,
}

impl Trial<'_> {
    fn run(&self) -> Checked<Value> {
        let models = LocalModels::read(self.workspace)?;
        let machine = Machine::new(self.workspace);
        machine.wait_for_memory()?;
        fs::create_dir_all(self.folder)?;
        let memory = self.options.memory;
        let mut command = Server::command(self.binary, &models, 16, self.options.utility);
        let mut startup = Metrics::new(self.workspace, self.binary, self.folder, "startup", memory)?;
        let mut server = Server::start(self.workspace, &mut command, &self.folder.join("server.log"), |pid| startup.sample(pid, "startup"))?;
        let mut phases = json!({});
        phases["startup"] = startup.finish(false)?;
        let mut summary = Value::Null;
        for (phase, count, rewind) in [("warmup", 8, false), ("agents", 16, false), ("rewind", 16, true)] {
            if rewind && !self.options.rewind {
                break;
            }
            let folder = if rewind { self.folder.join("rewind") } else { self.folder.to_path_buf() };
            fs::create_dir_all(&folder)?;
            let client = ClientCommand::wave(
                self.paths,
                count,
                &self.options.launch,
                rewind,
                self.orders.get(&count).cloned().unwrap_or_default(),
                folder.join("load.jsonl"),
            );
            let pid = server.id();
            let probe = self.probes && count == 16;
            let name = if probe { "fluidity" } else { "warmup" };
            let mut metrics = Metrics::new(self.workspace, self.binary, &folder, name, memory)?;
            let report = server.monitor(|| client.run(self.workspace), || metrics.sample(pid, if probe { phase } else { "warmup" }))?;
            phases[phase] = metrics.finish(probe)?;
            let turn = &report["per_turn"][0];
            CheckError::require(report["agents"] == count && turn["response_sha256"].as_array().is_some_and(|rows| rows.len() == count), "incomplete load")?;
            if count == 8 {
                summary = json!({"warmup_sha256":turn["response_sha256"]});
                continue;
            }
            let mut wave = phases[phase].clone();
            for key in ["response_sha256", "prompt_lengths", "cached_lengths", "launch_span_ms"] {
                wave[key] = turn[key].clone();
            }
            wave["generated_tokens"] = turn["completion_tokens"].clone();
            wave["prompt_tokens"] = report["prompt_tokens"].clone();
            wave["seconds"] = report["wall_seconds"].clone();
            wave["tokens_per_second"] = report["completion_tokens_per_second"].clone();
            wave["agent_ids"] = json!(self.options.launch.agent_ids);
            wave["start_interval_ms"] = json!(if self.options.launch.ordered { 40 } else { 0 });
            wave["start_order"] = report["start_order"].clone();
            writeln!(
                std::io::stdout(),
                "{phase}: {} prompt tokens, {} generated in {} s, {} tok/s",
                wave["prompt_tokens"],
                wave["generated_tokens"],
                wave["seconds"],
                wave["tokens_per_second"]
            )?;
            if rewind {
                CheckError::require(wave["cached_lengths"] == summary["prompt_lengths"], "not all prompt marks were restored")?;
                summary["rewind"] = wave;
            } else {
                wave["warmup_sha256"] = summary["warmup_sha256"].take();
                summary = wave;
            }
        }
        if memory {
            fs::write(self.folder.join("memory.json"), serde_json::to_vec_pretty(&phases)?)?;
            summary["memory"] = phases;
        }
        summary["binary"] = json!(self.binary);
        summary["utility"] = json!(self.options.utility);
        Ok(summary)
    }
}

impl LoadCommand {
    fn inputs(workspace: &Workspace, parent: &str) -> Checked<(PathBuf, Vec<PathBuf>)> {
        let root = workspace.path(parent);
        fs::create_dir_all(&root)?;
        let folder = Builder::new().prefix("load-").tempdir_in(root)?.keep();
        let revision = workspace.read("tests/recordings/v1/REVISION")?;
        let mut paths = Vec::new();
        let names = [
            "cli/bench",
            "cli/lab",
            "cli/run",
            "engine/draft",
            "engine/mod",
            "engine/weights",
            "formats/gguf",
            "gpu/mod",
            "lab/column",
            "lab/linear",
            "lab/machine",
            "model/config",
            "reference/mod",
            "serve/api",
            "serve/scheduler",
            "text/tokenizer",
        ];
        let system = String::from("docs/recherche/web-qwen4-et-services.md");
        for name in std::iter::once(system).chain(names.iter().map(|n| format!("src/{n}.rs"))) {
            let path = folder.join(&name);
            fs::create_dir_all(path.parent().or_fail(|| String::from("missing corpus folder"))?)?;
            let result = Command::new("git").current_dir(workspace.path(".")).args(["show", &format!("{}:{name}", revision.trim())]).output()?;
            CheckError::require(result.status.success(), format!("could not read {name} from the V1 commit"))?;
            fs::write(&path, result.stdout)?;
            paths.push(path);
        }
        writeln!(std::io::stdout(), "{}", folder.display())?;
        Ok((folder, paths))
    }

    fn orders(&self) -> Checked<BTreeMap<usize, Vec<usize>>> {
        let mut orders = BTreeMap::new();
        if let Some(path) = &self.ordered_by_length {
            for line in fs::read_to_string(path)?.lines() {
                let report: Value = serde_json::from_str(line)?;
                let lengths: Vec<u64> = serde_json::from_value(report["result"]["per_turn"][0]["prompt_lengths"].clone())?;
                let mut indices: Vec<_> = (0..lengths.len()).collect();
                indices.sort_by_key(|&i| lengths[i]);
                CheckError::require(indices.windows(2).all(|p| lengths[p[0]] != lengths[p[1]]), "control needs distinct lengths")?;
                orders.insert(indices.len(), indices);
            }
            CheckError::require(orders.keys().copied().eq([8, 16]), "expected warm-up and full wave")?;
        }
        Ok(orders)
    }

    pub(super) fn compare(result: &mut Value, expected: &Value, rewind: bool) -> Checked {
        let mut same = result["warmup_sha256"].as_array().is_some_and(|v| v.len() == 8) && result["warmup_sha256"] == expected["warmup_sha256"];
        for second in [false, true] {
            if second && !rewind {
                break;
            }
            let (wave, control) = if second { (&mut result["rewind"], &expected["rewind"]) } else { (&mut *result, expected) };
            for key in ["response_sha256", "prompt_lengths", "cached_lengths"] {
                CheckError::require(
                    wave[key].as_array().is_some_and(|a| a.len() == 16) && control[key].as_array().is_some_and(|a| a.len() == 16),
                    format!("expected 16 entries for {key}"),
                )?;
            }
            let diff: Vec<_> = (0usize..16).filter(|&i| wave["response_sha256"][i] != control["response_sha256"][i]).collect();
            same &= diff.is_empty() && ["prompt_lengths", "cached_lengths", "generated_tokens", "prompt_tokens"].iter().all(|&k| wave[k] == control[k]);
            wave["different_requests"] = json!(diff);
        }
        CheckError::require(same, "response hashes, lengths or token counts differ from the reference")
    }

    pub fn run(&self, workspace: &Workspace) -> Checked {
        let orders = self.orders()?;
        let (root, paths) = Self::inputs(workspace, "build/benchmarks")?;
        let mut expected = if let Some(path) = &self.reference { Some(serde_json::from_slice(&fs::read(path)?)?) } else { None };
        let reference = self.reference.clone().unwrap_or_else(|| root.join("0/summary.json"));
        for (i, binary) in self.binaries.iter().enumerate() {
            let folder = root.join(i.to_string());
            let mut result = Trial { workspace, binary, folder: &folder, paths: &paths, orders: &orders, options: self, probes: true }.run()?;
            result["reference"] = json!(reference);
            let control = expected.get_or_insert_with(|| result.clone());
            let comparison = Self::compare(&mut result, control, self.rewind);
            fs::write(folder.join("summary.json"), serde_json::to_vec_pretty(&result)?)?;
            comparison?;
        }
        Ok(())
    }

    pub fn paired(workspace: &Workspace, binary: &str) -> Checked {
        let (root, paths) = Self::inputs(workspace, "build/bench-ab")?;
        let mut seconds = [Vec::new(), Vec::new()];
        let mut tokens = None;
        let options = Self::default();
        for pair in 0..3 {
            for side in if pair == 1 { [1, 0] } else { [0, 1] } {
                let (name, program) = [("v1", ParityLiveCommand::REFERENCE_BINARY), ("current", binary)][side];
                let folder = root.join(format!("{pair}-{name}"));
                let row =
                    Trial { workspace, binary: program, folder: &folder, paths: &paths, orders: &BTreeMap::new(), options: &options, probes: false }.run()?;
                let n = row["prompt_tokens"].as_u64().unwrap_or_default();
                CheckError::require(n > 0 && *tokens.get_or_insert(n) == n, "inconsistent G8 prompt counts")?;
                seconds[side].push(row["seconds"].as_f64().or_fail(|| String::from("no duration"))?);
            }
        }
        let [v1, current] = seconds.map(|samples| BenchSide::median(&samples));
        let limit = 71.57 * 1.03;
        let ratio = current / v1;
        let summary = json!({"median_seconds":{"v1":v1,"current":current},"limit_seconds":limit,"current_over_v1":ratio,"fits_time_budget":current<=limit,"within_three_percent_of_v1":ratio<=1.03});
        fs::write(root.join("summary.json"), serde_json::to_vec_pretty(&summary)?)?;
        writeln!(std::io::stdout(), "load: {summary}")?;
        CheckError::require(current <= limit && ratio <= 1.03, "load exceeds G8 time budget or V1 by more than 3%")
    }
}
