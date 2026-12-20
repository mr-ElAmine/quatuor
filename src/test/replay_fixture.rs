use std::collections::BTreeMap;
use std::fmt::Write;

use serde_json::Value;
use sha2::Digest;
use sha2::Sha256;

use crate::test::recordings_fixture::recording;

/// One V1 scenario of `tests/recordings/v1/`, as the GPU-free replay reads it: its command line, its cycles from
/// `summary.trimmed.json`, its token lines and its prompts.
pub struct ReplayScenario {
    name: String,
    summary: Value,
    token_lines: Vec<String>,
    prompts: Value,
}

impl ReplayScenario {
    /// The start of a token line: in the canonical form of `.cache/recordings/v1/FORMAT.md` (keys in byte order),
    /// `event` comes first only in `cycle`, `cycle_end` and `accept`; every GPU event has an earlier key, `barrier`
    /// or `cb`.
    const TOKEN_LINE: &str = "{\"event\":";

    /// The start of the line that opens a cycle segment.
    const CYCLE_LINE: &str = "{\"event\":\"cycle\",";

    /// The scenario `name`, such as `c-run-nodraft`.
    pub fn read(name: &str) -> Self {
        let summary: Value = serde_json::from_str(&recording("summary.trimmed.json")).unwrap();
        let prompts: Value = serde_json::from_str(&recording("prompts.json")).unwrap();
        Self {
            name: name.to_owned(),
            summary: summary["scenarios"][name].clone(),
            token_lines: recording(&format!("{name}.tokens.jsonl")).lines().map(str::to_owned).collect(),
            prompts,
        }
    }

    /// The command line, `quatuor` first; a final double-quoted argument, the prompt, is one argument.
    pub fn arguments(&self) -> Vec<String> {
        let command = self.summary["command"].as_str().unwrap();
        let (words, prompt) = match command.split_once(" \"") {
            Some((words, quoted)) => (words, quoted.strip_suffix('"')),
            None => (command, None),
        };
        words.split_whitespace().chain(prompt).map(str::to_owned).collect()
    }

    /// The tokens of each `cycle_end` line, in order: the readbacks of the GPU mock.
    pub fn cycle_ends(&self) -> Vec<Vec<u32>> {
        self.token_lines
            .iter()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|event| event["event"] == "cycle_end")
            .map(|event| Self::ids(&event["tokens"]))
            .collect()
    }

    /// The prompt ids of the scenario, in V1's order.
    pub fn prompts(&self) -> Vec<Vec<u32>> {
        self.prompts["scenarios"][&self.name]["prompts"].as_array().unwrap().iter().map(Self::ids).collect()
    }

    /// The special ids of `prompts.json`: `eos`, and the id of each special token by its text.
    pub fn special_ids(&self) -> BTreeMap<String, u32> {
        let ids = self.prompts["special_ids"].as_object().unwrap();
        ids.iter().map(|(text, id)| (text.clone(), u32::try_from(id.as_u64().unwrap()).unwrap())).collect()
    }

    /// Fails unless `lines`, the recorder's lines of the replay, are V1's: the token lines one by one, then the SHA-256
    /// of the GPU lines of each cycle segment (from a `cycle` line to the next one).
    pub fn check(&self, lines: &[String]) {
        let name = &self.name;
        let tokens: Vec<&String> = lines.iter().filter(|line| line.starts_with(Self::TOKEN_LINE)).collect();
        for (number, (line, recorded)) in (1..).zip(tokens.iter().zip(&self.token_lines)) {
            assert_eq!(*line, recorded, "{name}: token line {number} differs from line {number} of tests/recordings/v1/{name}.tokens.jsonl");
        }
        assert_eq!(tokens.len(), self.token_lines.len(), "{name}: the replay wrote {} token lines, V1 {}", tokens.len(), self.token_lines.len());
        let starts: Vec<usize> = (0..lines.len()).filter(|&index| lines[index].starts_with(Self::CYCLE_LINE)).collect();
        assert_eq!(starts.first(), Some(&0), "{name}: lines before the first cycle (V1 has none)");
        let cycles = self.summary["per_cycle"].as_array().unwrap();
        assert_eq!(starts.len(), cycles.len(), "{name}: the replay ran {} cycles, V1 {}", starts.len(), cycles.len());
        for (number, (index, cycle)) in (1..).zip(starts.iter().zip(cycles)) {
            let end = starts.get(number).copied().unwrap_or(lines.len());
            let gpu: Vec<&String> = lines[*index..end].iter().filter(|line| !line.starts_with(Self::TOKEN_LINE)).collect();
            let mut hasher = Sha256::new();
            for line in &gpu {
                hasher.update(line.as_bytes());
                hasher.update(b"\n");
            }
            let mut hash = String::new();
            for byte in hasher.finalize() {
                write!(hash, "{byte:02x}").unwrap();
            }
            let dispatches = gpu.iter().filter(|line| line.contains("\"event\":\"dispatch\"")).count();
            let begins = gpu.iter().filter(|line| line.contains("\"event\":\"begin\"")).count();
            assert_eq!(
                hash,
                cycle["sha256_gpu"].as_str().unwrap(),
                "{name}: the GPU lines of cycle {number} differ from V1's. Replay: {dispatches} dispatches, {begins} command buffers; V1: {} \
                 dispatches, {} command buffers (verify {}, heads {}, slots [slot, pos, rows] {}). Equal counts put the difference inside a \
                 line: run `make parity-live SCENARIOS={name}` and compare build/parity-live/recordings/{name}.jsonl with .cache/recordings/v1/{name}.jsonl.",
                cycle["dispatches"],
                cycle["command_buffers"],
                cycle["verify"],
                cycle["heads"],
                cycle["slots"]
            );
        }
    }

    fn ids(list: &Value) -> Vec<u32> {
        list.as_array().unwrap().iter().map(|id| u32::try_from(id.as_u64().unwrap()).unwrap()).collect()
    }
}
