use std::collections::BTreeMap;
use std::collections::BTreeSet;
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

    /// What precedes the kernel's name in a dispatch line.
    const KERNEL_KEY: &str = "\"kernel\":\"";

    /// The tokens of the draft's vocabulary head that keep their own id as head row: every id below V1's default
    /// `--draft-vocab`, which no scenario changes (the head then adds the control tokens above it).
    const HEAD_ROWS: u32 = 65_536;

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

    /// Every scenario of `summary.trimmed.json`.
    pub fn every() -> Vec<Self> {
        let summary: Value = serde_json::from_str(&recording("summary.trimmed.json")).unwrap();
        summary["scenarios"].as_object().unwrap().keys().map(|name| Self::read(name)).collect()
    }

    /// The command line, `quatuor` first, up to the `;` after which g's command tells the requests that
    /// `tools/record.py` sends. A final double-quoted argument, the prompt, is one argument; the shell gives
    /// `$(cat inputs/<file>)` the text of `tests/recordings/v1/inputs/<file>` without its final newlines.
    pub fn arguments(&self) -> Vec<String> {
        let command = self.summary["command"].as_str().unwrap();
        let command = command.split_once(" ; ").map_or(command, |(line, _)| line);
        let (words, prompt) = match command.split_once(" \"") {
            Some((words, quoted)) => (words, quoted.strip_suffix('"')),
            None => (command, None),
        };
        let prompt = prompt.map(|text| match text.strip_prefix("$(cat ").and_then(|file| file.strip_suffix(')')) {
            Some(file) => recording(file).trim_end_matches('\n').to_owned(),
            None => text.to_owned(),
        });
        words.split_whitespace().map(str::to_owned).chain(prompt).collect()
    }

    /// The number of verify cycles: as many draft proposals.
    pub fn verify_cycles(&self) -> usize {
        usize::try_from(self.summary["verify_cycles"].as_u64().unwrap()).unwrap()
    }

    /// The dispatches of each kernel over the whole scenario, as V1 recorded them.
    pub fn kernels(&self) -> BTreeMap<String, u64> {
        self.summary["kernels"].as_object().unwrap().iter().map(|(kernel, count)| (kernel.clone(), count.as_u64().unwrap())).collect()
    }

    /// The tokens of each `cycle_end` line, in order: the readbacks of the target's cycles.
    pub fn cycle_ends(&self) -> Vec<Vec<u32>> {
        self.events().filter(|event| event["event"] == "cycle_end").map(|event| Self::ids(&event["tokens"])).collect()
    }

    /// The draws of the draft's proposals, one per verify cycle, in order: the readbacks of the draft. For each slot
    /// of the verify cycle, in its order (the proposal's), the head rows of the drafted tokens that it verifies, its
    /// tokens after the first (the last token kept).
    pub fn draws(&self) -> Vec<Vec<Vec<u32>>> {
        let name = &self.name;
        assert!(!self.arguments().iter().any(|argument| argument == "--draft-vocab"), "{name}: the head rows assume V1's default --draft-vocab");
        let verifies = self.events().filter(|event| event["event"] == "cycle" && event["verify"] == true);
        let draws: Vec<Vec<Vec<u32>>> =
            verifies.map(|event| event["slots"].as_array().unwrap().iter().map(|slot| Self::ids(&slot["tokens"])[1..].to_vec()).collect()).collect();
        assert!(draws.iter().flatten().flatten().all(|&token| token < Self::HEAD_ROWS), "{name}: a drafted token past the head rows that keep their id");
        draws
    }

    /// The prompt ids of the scenario, in V1's order.
    pub fn prompts(&self) -> Vec<Vec<u32>> {
        self.prompts["scenarios"][&self.name]["prompts"].as_array().unwrap().iter().map(Self::ids).collect()
    }

    /// The warm-up of g: the user message that `serve` renders before it listens, and its prompt ids.
    pub fn warm_up(&self) -> (String, Vec<u32>) {
        let warm_up = &self.prompts["scenarios"][&self.name]["warmup"];
        (warm_up["text"].as_str().unwrap().to_owned(), Self::ids(&warm_up["prompt"]))
    }

    /// The requests of g, in the order that `tools/record.py` sent them.
    pub fn requests(&self) -> Vec<ReplayRequest> {
        let requests = self.prompts["scenarios"][&self.name]["requests"].as_array().unwrap();
        requests
            .iter()
            .map(|request| ReplayRequest {
                prompt: Self::ids(&request["prompt"]),
                head: usize::try_from(request["head"].as_u64().unwrap()).unwrap(),
                max_tokens: usize::try_from(request["body"]["max_tokens"].as_u64().unwrap()).unwrap(),
            })
            .collect()
    }

    /// The special ids of `prompts.json`: `eos`, and the id of each special token by its text.
    pub fn special_ids(&self) -> BTreeMap<String, u32> {
        let ids = self.prompts["special_ids"].as_object().unwrap();
        ids.iter().map(|(text, id)| (text.clone(), u32::try_from(id.as_u64().unwrap()).unwrap())).collect()
    }

    /// Fails unless `lines`, the recorder's lines of the replay, are V1's: the token lines one by one, then for each cycle
    /// segment (from a `cycle` line to the next one) the SHA-256 of its GPU lines, then the SHA-256 of all its lines in
    /// order, which fixes the place of each token line among the GPU lines.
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
        let mut kernels: BTreeMap<String, u64> = BTreeMap::new();
        for line in lines {
            if let Some((kernel, _)) = line.split_once(Self::KERNEL_KEY).and_then(|(_, rest)| rest.split_once('"')) {
                *kernels.entry(kernel.to_owned()).or_default() += 1;
            }
        }
        let recorded = self.kernels();
        let names: BTreeSet<&String> = kernels.keys().chain(recorded.keys()).collect();
        let differences: Vec<String> = names
            .into_iter()
            .filter(|kernel| kernels.get(*kernel) != recorded.get(*kernel))
            .map(|kernel| format!("{kernel} {} against {}", kernels.get(kernel).unwrap_or(&0), recorded.get(kernel).unwrap_or(&0)))
            .collect();
        assert!(differences.is_empty(), "{name}: kernels dispatched a different number of times than by V1 (replay against V1): {}", differences.join(", "));
        for (number, (index, cycle)) in (1..).zip(starts.iter().zip(cycles)) {
            let end = starts.get(number).copied().unwrap_or(lines.len());
            let segment = &lines[*index..end];
            let gpu: Vec<&String> = segment.iter().filter(|line| !line.starts_with(Self::TOKEN_LINE)).collect();
            let hash = Self::sha256(gpu.iter().copied());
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
            let places: Vec<usize> = (1..).zip(segment).filter(|(_, line)| line.starts_with(Self::TOKEN_LINE)).map(|(place, _)| place).collect();
            assert_eq!(
                Self::sha256(segment),
                cycle["sha256"].as_str().unwrap(),
                "{name}: a token line moved among the GPU lines of cycle {number}: the cycle has V1's GPU lines and V1's token lines, in \
                 another order. The replay writes them at lines {places:?} of the cycle's {} lines; V1's cycle starts at line {} of \
                 .cache/recordings/v1/{name}.jsonl.",
                segment.len(),
                index + 1
            );
        }
    }

    /// The SHA-256 of `lines`, each followed by `\n`, in lowercase hexadecimal: the form of the hashes of
    /// `summary.trimmed.json`.
    fn sha256<'l>(lines: impl IntoIterator<Item = &'l String>) -> String {
        let mut hasher = Sha256::new();
        for line in lines {
            hasher.update(line.as_bytes());
            hasher.update(b"\n");
        }
        let mut hash = String::new();
        for byte in hasher.finalize() {
            write!(hash, "{byte:02x}").unwrap();
        }
        hash
    }

    /// The token lines, read as JSON.
    fn events(&self) -> impl Iterator<Item = Value> {
        self.token_lines.iter().map(|line| serde_json::from_str::<Value>(line).unwrap())
    }

    fn ids(list: &Value) -> Vec<u32> {
        list.as_array().unwrap().iter().map(|id| u32::try_from(id.as_u64().unwrap()).unwrap()).collect()
    }
}

/// A request of g as the scheduler receives it: the prompt ids, the length of their head (the system messages that
/// agents share) and the token budget of the request's body.
pub struct ReplayRequest {
    pub prompt: Vec<u32>,
    pub head: usize,
    pub max_tokens: usize,
}
