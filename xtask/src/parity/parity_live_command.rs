use crate::bench::machine_types::Machine;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::check::check_constants::BUILD_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::parity::local_models_types::LocalModels;

/// `cargo xtask parity-live` (G2): records the scenarios with the release binary and compares each file with V1's.
pub struct ParityLiveCommand {
    workspace: Workspace,
    scenarios: Vec<String>,
}

/// The first line where two files differ.
pub struct LineDifference {
    line: usize,
    expected: String,
    actual: String,
}

impl LineDifference {
    /// The line number, from 1.
    pub fn line(&self) -> usize {
        self.line
    }

    pub fn expected(&self) -> &str {
        &self.expected
    }

    pub fn actual(&self) -> &str {
        &self.actual
    }
}

impl ParityLiveCommand {
    const SCENARIOS: [&str; 7] =
        ["a-run-draft", "b-run-draft-exact", "c-run-nodraft", "d-bench-8-draft", "e-bench-16-draft", "f-run-long-draft", "g-serve-4-slots"];

    /// The scenario that starts a server: its answers are compared too.
    const SERVER_SCENARIO: &str = "g-serve-4-slots";

    const REFERENCE_DIRECTORY: &str = ".cache/recordings/v1";

    const RECORDER_SCRIPT: &str = "tools/parity/record.py";

    pub const BINARY: &str = "build/release/quatuor";

    /// Longest line shown in a difference.
    const SHOWN_CHARACTERS: usize = 240;

    pub fn new(workspace: Workspace, scenarios: Vec<String>) -> Self {
        Self { workspace, scenarios }
    }

    /// The first line where `actual` differs from `expected`, or `None` when the bytes are equal.
    pub fn first_difference(expected: &[u8], actual: &[u8]) -> Option<LineDifference> {
        let mut expected_lines = expected.split(|byte| *byte == b'\n');
        let mut actual_lines = actual.split(|byte| *byte == b'\n');
        let mut line = 1;
        loop {
            let (left, right) = (expected_lines.next(), actual_lines.next());
            if left.is_none() && right.is_none() {
                return None;
            }
            if left != right {
                return Some(LineDifference { line, expected: Self::shown(left), actual: Self::shown(right) });
            }
            line += 1;
        }
    }

    fn shown(line: Option<&[u8]>) -> String {
        let Some(bytes) = line else {
            return String::from("<end of file>");
        };
        if bytes.is_empty() {
            return String::from("<empty>");
        }
        let text = String::from_utf8_lossy(bytes);
        let mut shown: String = text.chars().take(Self::SHOWN_CHARACTERS).collect();
        if text.chars().count() > Self::SHOWN_CHARACTERS {
            shown.push_str("...");
        }
        shown
    }

    /// The scenarios named on the command line, or all of them.
    fn selected(&self) -> Result<Vec<&str>, CheckError> {
        if self.scenarios.is_empty() {
            return Ok(Self::SCENARIOS.to_vec());
        }
        let mut selected = Vec::new();
        for name in &self.scenarios {
            let known = Self::SCENARIOS.iter().find(|known| **known == name.as_str());
            selected.push(*known.or_fail(|| format!("unknown scenario `{name}`; the scenarios are {}", Self::SCENARIOS.join(", ")))?);
        }
        Ok(selected)
    }

    /// The files one scenario writes, relative to a recordings folder.
    fn files(scenario: &str) -> Vec<String> {
        let mut files = vec![format!("{scenario}.jsonl")];
        if scenario == Self::SERVER_SCENARIO {
            files.push(format!("{scenario}.answers.json"));
        }
        files
    }

    fn text(path: &Path) -> Result<&str, CheckError> {
        path.to_str().or_fail(|| format!("{} is not UTF-8", path.display()))
    }

    pub fn http(workspace: &Workspace) -> Result<(), CheckError> {
        Self::compare_binaries(workspace, "tools/parity/http_parity.py", Self::BINARY, &[])
    }

    pub fn cli(workspace: &Workspace) -> Result<(), CheckError> {
        Self::compare_binaries(workspace, "tools/parity/cli_parity.py", Self::BINARY, &["--expected-version", env!("CARGO_PKG_VERSION")])
    }

    pub fn compare_binaries(workspace: &Workspace, script: &str, binary: &str, options: &[&str]) -> Result<(), CheckError> {
        Machine::new(workspace).refuse_busy()?;
        let models = LocalModels::read(workspace)?;
        let args = ["-I", script, "--reference", ".cache/v1-build/release/quatuor", "--binary", binary, "--target", models.target(), "--draft", models.draft()];
        if workspace.stream("python3", &[args.as_slice(), options].concat())? {
            return Ok(());
        }
        Err(CheckError::new(format!("{script} failed, see its output above")))
    }

    /// Records the scenarios, one process at a time, into `output`.
    fn record(&self, scenarios: &[&str], models: &LocalModels, output: &Path, logs: &Path) -> Result<(), CheckError> {
        let binary = self.workspace.path(Self::BINARY);
        if !binary.is_file() {
            return Err(CheckError::new(format!("{} is missing\nfix: run `make release`.", Self::BINARY)));
        }
        for scenario in scenarios {
            for file in Self::files(scenario) {
                let stale = output.join(file);
                if stale.exists() {
                    fs::remove_file(&stale).or_fail(|| format!("cannot remove {}", stale.display()))?;
                }
            }
        }
        fs::create_dir_all(output).or_fail(|| format!("cannot create {}", output.display()))?;
        fs::create_dir_all(logs).or_fail(|| format!("cannot create {}", logs.display()))?;
        let mut args = vec!["-I", Self::RECORDER_SCRIPT, "--binary", Self::text(&binary)?, "--target", models.target(), "--draft", models.draft()];
        args.extend(["--check-stdout", "--out", Self::text(output)?, "--logs", Self::text(logs)?]);
        args.extend(scenarios);
        if self.workspace.stream("python3", &args)? {
            return Ok(());
        }
        Err(CheckError::new(format!("{} failed; the process outputs are in {}", Self::RECORDER_SCRIPT, logs.display())))
    }

    /// The differences of one scenario's files with V1's, one message each.
    fn compare(&self, scenario: &str, output: &Path) -> Result<Vec<String>, CheckError> {
        let reference = self.workspace.path(Self::REFERENCE_DIRECTORY);
        let mut findings = Vec::new();
        for file in Self::files(scenario) {
            let expected = fs::read(reference.join(&file)).or_fail(|| format!("cannot read the V1 recording {}/{file}", Self::REFERENCE_DIRECTORY))?;
            let Ok(actual) = fs::read(output.join(&file)) else {
                findings.push(format!("{scenario}: {file} was not written"));
                continue;
            };
            if let Some(difference) = Self::first_difference(&expected, &actual) {
                findings.push(format!(
                    "{scenario}: {file} differs from V1 at line {}\n  V1:   {}\n  current: {}",
                    difference.line(),
                    difference.expected(),
                    difference.actual()
                ));
            }
        }
        Ok(findings)
    }

    pub fn run(&self) -> Result<(), CheckError> {
        let scenarios = self.selected()?;
        let models = LocalModels::read(&self.workspace)?;
        let folder = self.workspace.path(BUILD_DIRECTORY).join("parity-live");
        let output = folder.join("recordings");
        self.record(&scenarios, &models, &output, &folder.join("logs"))?;
        let mut out = std::io::stdout();
        let mut findings = Vec::new();
        for scenario in &scenarios {
            let found = self.compare(scenario, &output)?;
            let verdict = if found.is_empty() { "byte-identical" } else { "DIFFERENT" };
            writeln!(out, "parity-live: {scenario}: {verdict}").or_fail(|| String::from("cannot write to stdout"))?;
            findings.extend(found);
        }
        if !findings.is_empty() {
            return Err(CheckError::new(format!(
                "{}\nfix: compare `per_cycle[i].sha256_gpu` of summary.json to find the first cycle whose GPU work differs (see docs/standards/tests.md).",
                findings.join("\n")
            )));
        }
        writeln!(out, "parity-live: all {} scenarios are byte-identical to V1", scenarios.len()).or_fail(|| String::from("cannot write to stdout"))
    }
}
