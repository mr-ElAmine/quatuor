use clap::Args;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::parity::logits_command::LogitsCommand;
use crate::parity::record_command::RecordCommand;

#[derive(Args)]
pub struct SummaryCommand {
    folder: PathBuf,
    #[arg(long)]
    second: Option<PathBuf>,
    #[arg(long)]
    trimmed: bool,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value = "V1 reference plus recorder.patch")]
    source: String,
}

#[derive(Serialize)]
struct Summary<'a> {
    format: &'static str,
    source: &'a str,
    machine: &'static str,
    models: Models,
    scenarios: BTreeMap<String, Scenario>,
}

#[derive(Serialize)]
struct Models {
    #[serde(rename = "<target>")]
    target: &'static str,
    #[serde(rename = "<draft>")]
    draft: &'static str,
}

#[derive(Default, Serialize)]
pub(super) struct Scenario {
    command: String,
    file: String,
    bytes: usize,
    lines: usize,
    preamble_lines: usize,
    cycles: usize,
    verify_cycles: usize,
    total_dispatches: usize,
    events: BTreeMap<String, usize>,
    command_buffers: BTreeMap<String, usize>,
    kernels: BTreeMap<String, usize>,
    buffer_lengths: Vec<u64>,
    per_cycle: Vec<TraceCycle>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Serialize)]
struct TraceCycle {
    cycle: usize,
    verify: bool,
    heads: Value,
    slots: Vec<[u64; 3]>,
    dispatches: usize,
    command_buffers: usize,
    sha256: String,
    sha256_gpu: String,
}

#[derive(Default)]
struct Segment {
    all: Sha256,
    gpu: Sha256,
}

#[derive(Default)]
struct SlotHistory {
    current: BTreeMap<u64, usize>,
    tokens: BTreeMap<u64, Vec<u64>>,
    streams: Vec<Stream>,
}

#[derive(Serialize)]
struct Stream {
    slot: u64,
    tokens: Vec<u64>,
}

impl SlotHistory {
    fn accept(&mut self, entry: &Value, verify: bool) -> Checked {
        let slot = entry["slot"].as_u64().or_fail(|| String::from("missing slot"))?;
        let ids: Vec<u64> = serde_json::from_value(entry["tokens"].clone())?;
        self.tokens.entry(slot).or_default().extend(&ids);
        if !verify || !self.current.contains_key(&slot) {
            self.current.insert(slot, self.streams.len());
            self.streams.push(Stream { slot, tokens: Vec::new() });
        }
        let index = self.current.get(&slot).or_fail(|| String::from("unknown slot"))?;
        self.streams[*index].tokens.extend(ids);
        Ok(())
    }
}

impl Segment {
    fn finish(&mut self, summary: &mut Scenario) {
        if let Some(cycle) = summary.per_cycle.last_mut() {
            cycle.sha256 = LogitsCommand::hex(&self.all.finalize_reset());
            cycle.sha256_gpu = LogitsCommand::hex(&self.gpu.finalize_reset());
        }
    }
}

impl Scenario {
    fn begin(&mut self, entry: &Value) -> Checked {
        let verify = entry["verify"].as_bool().or_fail(|| String::from("missing verification flag"))?;
        let mut slots = Vec::new();
        for row in entry["slots"].as_array().or_fail(|| String::from("missing cycle slots"))? {
            let slot = row["slot"].as_u64().or_fail(|| String::from("missing slot"))?;
            let pos = row["pos"].as_u64().or_fail(|| String::from("missing position"))?;
            let tokens = row["tokens"].as_array().or_fail(|| String::from("missing tokens"))?;
            slots.push([slot, pos, tokens.len() as u64]);
        }
        self.cycles += 1;
        self.verify_cycles += usize::from(verify);
        self.per_cycle.push(TraceCycle {
            cycle: self.cycles,
            verify,
            heads: entry["heads"].clone(),
            slots,
            dispatches: 0,
            command_buffers: 0,
            sha256: String::new(),
            sha256_gpu: String::new(),
        });
        Ok(())
    }

    fn dispatch(&mut self, entry: &Value) -> Checked {
        let kernel = entry["kernel"].as_str().or_fail(|| String::from("missing kernel"))?;
        *self.kernels.entry(kernel.to_owned()).or_default() += 1;
        self.total_dispatches += 1;
        let buffers = entry["buffers"].as_array().or_fail(|| String::from("missing buffers"))?;
        for (i, binding) in buffers.iter().enumerate() {
            let [index, length, _, id]: [u64; 4] = serde_json::from_value(binding.clone())?;
            if id == self.buffer_lengths.len() as u64 {
                self.buffer_lengths.push(length);
            }
            CheckError::require(
                index == i as u64 && self.buffer_lengths.get(id as usize) == Some(&length),
                format!("{}:{} invalid buffer {binding}", self.file, self.lines),
            )?;
        }
        Ok(())
    }

    pub(super) fn read(path: &Path, command: String, trimmed: bool, second: Option<&Path>) -> Checked<Self> {
        let file = path.file_name().and_then(|n| n.to_str()).or_fail(|| String::from("invalid trace name"))?.to_owned();
        let data = fs::read_to_string(path)?;
        CheckError::require(data.ends_with('\n'), format!("{file} does not end with a newline"))?;
        let mut result = Self {
            command,
            file,
            bytes: data.len(),
            command_buffers: BTreeMap::from([(String::from("main"), 0), (String::from("side"), 0)]),
            ..Self::default()
        };
        let mut segment = Segment::default();
        let mut streams = SlotHistory::default();
        for line in data.split_inclusive('\n') {
            let entry: Value = serde_json::from_str(line)?;
            result.lines += 1;
            if serde_json::to_string(&entry)? != line[..line.len() - 1] {
                return Err(CheckError::new(format!("{}:{} not canonical", result.file, result.lines)));
            }
            let event = entry["event"].as_str().or_fail(|| String::from("missing event"))?;
            *result.events.entry(event.to_owned()).or_default() += 1;
            if let Some(queue) = entry["queue"].as_str() {
                *result.command_buffers.entry(queue.to_owned()).or_default() += 1;
            }
            match event {
                "cycle" => {
                    segment.finish(&mut result);
                    result.begin(&entry)?;
                }
                "dispatch" => result.dispatch(&entry)?,
                "accept" => streams.accept(&entry, result.per_cycle.last().is_some_and(|c| c.verify))?,
                _ => {}
            }
            if let Some(cycle) = result.per_cycle.last_mut() {
                cycle.dispatches += usize::from(event == "dispatch");
                cycle.command_buffers += usize::from(event == "begin");
                segment.all.update(line.as_bytes());
                if matches!(event, "begin" | "dispatch" | "send" | "commit" | "wait") {
                    segment.gpu.update(line.as_bytes());
                }
            } else {
                result.preamble_lines += 1;
            }
        }
        segment.finish(&mut result);
        if let Some(folder) = second {
            let identical = fs::read(folder.join(&result.file))? == data.as_bytes();
            result.extra.insert(
                String::from("determinism"),
                json!({"runs":2,"identical":identical,"note":"recorded twice, each in a fresh process; the second file compared byte for byte"}),
            );
            CheckError::require(identical, format!("{} differs between recordings", result.file))?;
        }
        if trimmed {
            result.extra.clear();
        } else {
            if result.verify_cycles == 0 {
                streams.streams = streams.tokens.iter().map(|(&slot, tokens)| Stream { slot, tokens: tokens.clone() }).collect();
            }
            result.extra.insert(String::from("sha256"), json!(LogitsCommand::sha256(data.as_bytes())));
            result.extra.insert(String::from("tokens_per_slot"), json!(streams.tokens));
            result.extra.insert(String::from("streams"), json!(streams.streams));
            result.extra.insert(String::from("dispatches_per_cycle"), json!(result.per_cycle.iter().map(|c| c.dispatches).collect::<Vec<_>>()));
            let answers = path.with_extension("answers.json");
            if answers.try_exists()? {
                let items: Vec<Value> = serde_json::from_slice(&fs::read(answers)?)?;
                let mut requests = Vec::new();
                for item in items {
                    let choice = &item["answer"]["choices"][0];
                    let mut usage = item["answer"]["usage"].clone();
                    if let Some(obj) = usage.as_object_mut() {
                        obj.remove("timings");
                    }
                    requests.push(json!({"request":item["request"],"body":item["body"],"content":choice["message"]["content"],"finish_reason":choice["finish_reason"],"usage":usage}));
                }
                result.extra.insert(String::from("requests"), json!(requests));
            }
        }
        Ok(result)
    }
}

impl SummaryCommand {
    fn paths(folder: &Path) -> Checked<Vec<PathBuf>> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(folder)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "jsonl") {
                paths.push(path);
            }
        }
        CheckError::require(!paths.is_empty(), format!("no traces in {}", folder.display()))?;
        paths.sort();
        Ok(paths)
    }

    pub fn run(&self, workspace: &Workspace) -> Checked {
        let mut commands = RecordCommand::commands(workspace)?;
        let mut scenarios = BTreeMap::new();
        for path in Self::paths(&self.folder)? {
            let name = path.file_stem().and_then(|n| n.to_str()).or_fail(|| String::from("invalid scenario name"))?;
            let row = Scenario::read(&path, commands.remove(name).unwrap_or_default(), self.trimmed, self.second.as_deref())?;
            writeln!(std::io::stdout(), "{name}: {} lines, {} cycles, {} dispatches", row.lines, row.cycles, row.total_dispatches)?;
            scenarios.insert(name.to_owned(), row);
        }
        let result = Summary {
            format: "FORMAT.md",
            source: &self.source,
            machine: "Apple M2 Pro, 19-core GPU, 32 GB",
            models: Models { target: "Qwen4-35B-A3B UD-IQ1_M GGUF (2 shards)", draft: "incoai/Qwen4-35B-A3B-DFlash2 (safetensors)" },
            scenarios,
        };
        let mut bytes = if self.trimmed { serde_json::to_vec(&result)? } else { RecordCommand::encode(&result)? };
        bytes.push(b'\n');
        let default = self.folder.join(if self.trimmed { "summary.trimmed.json" } else { "summary.json" });
        fs::write(self.out.as_ref().unwrap_or(&default), bytes)?;
        Ok(())
    }

    /// The six arena lengths are independent measurements from V1's GPU trace.
    pub fn weights(folder: &Path, out: &Path) -> Checked {
        let arenas = [9_836_216_320_u64, 218_103_808, 7_204_864, 360_226_816, 256, 431_104];
        let mut offsets = arenas.map(|_| BTreeSet::new());
        for path in Self::paths(folder)? {
            let mut ids = BTreeMap::new();
            for line in fs::read_to_string(&path)?.lines().filter(|l| l.contains(r#""event":"dispatch""#)) {
                let entry: Value = serde_json::from_str(line)?;
                let bindings: Vec<[u64; 4]> = serde_json::from_value(entry["buffers"].clone())?;
                for [_, length, offset, id] in bindings {
                    if let Some(index) = arenas.iter().position(|&n| n == length) {
                        CheckError::require(*ids.entry(length).or_insert(id) == id, format!("{} binds two arenas of {length} bytes", path.display()))?;
                        offsets[index].insert(offset);
                    }
                }
            }
        }
        let mut fields = Vec::new();
        for (length, values) in arenas.iter().zip(offsets) {
            CheckError::require(!values.is_empty(), format!("no offsets for {length} bytes"))?;
            fields.push(format!("  \"{length}\": {}", serde_json::to_string(&values)?.replace(',', ", ")));
        }
        fs::write(out, format!("{{\n{}\n}}\n", fields.join(",\n")))?;
        Ok(())
    }
}
