use std::fs;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime};

use serde::Serialize;

use crate::bench::bench_point_types::BenchComparison;
use crate::bench::bench_point_types::BenchPoint;
use crate::bench::machine_types::Machine;
use crate::bench::probe_types::{Probe, ProbeComparison};
use crate::check::check_constants::BUILD_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::parity::local_models_types::LocalModels;
use crate::parity::logits_command::LogitsCommand;
use crate::parity::parity_live_command::ParityLiveCommand;

/// `cargo xtask bench-ab` (§11.8, G6): `bench` with V1's binary (A) and the release binary (B) in turn, after one
/// warm-up run each; the pairs alternate their order, AB then BA, so that neither binary always runs second. Each run
/// waits for a calm machine. The median throughput of B must reach 0.99 × A's at each stream count.
pub struct BenchAbCommand {
    workspace: Workspace,
    /// The quick form: streams 1 and 8, 4 pairs; otherwise the full form.
    quick: bool,
    /// The control: V1's binary on both sides, to measure the noise of the machine.
    control: bool,
    candidate: String,
}

/// The stream counts and the number of pairs of one form of the protocol: even, so that each order runs as often.
pub(super) struct BenchForm {
    name: &'static str,
    /// The `--streams` value: one process measures every count, and its journal gets one line per count.
    streams: &'static str,
    counts: &'static [usize],
    pairs: usize,
    /// The pairs when a ratio lies within `BenchComparison::MARGIN` of the limit after `pairs`.
    extended: usize,
}

impl BenchForm {
    /// Once the initial sample calls for an extension, finish all remaining AB/BA pairs.
    pub(super) fn complete(&self, count: usize, close: bool) -> bool {
        count >= self.extended || (count == self.pairs && !close)
    }
}

/// The line appended to `results.jsonl` after each comparison.
#[derive(Serialize)]
struct BenchAbRecord<'a> {
    unix_time: u64,
    form: &'a str,
    a: &'a str,
    b: &'a str,
    control: bool,
    pairs: usize,
    pass: bool,
    comparisons: &'a [BenchComparison],
    probes: &'a [ProbeComparison],
    samples: &'a [Vec<Probe>; 2],
}

impl BenchAbCommand {
    /// The pristine V1 binary (S0).
    const BINARY_A: &str = ".cache/v1-build/release/quatuor";

    /// The journals and results, under the build folder.
    const OUTPUT: &str = "bench-ab";

    const RESULTS: &str = "results.jsonl";

    /// Tokens each stream generates: at 64, one stream ran about 16 cycles and single runs varied by 8 %.
    const TOKENS: &str = "256";

    /// Hexadecimal digits of each binary's sha256 shown.
    const SHA_PREFIX: usize = 12;

    pub(super) const QUICK: BenchForm = BenchForm { name: "quick", streams: "1,8", counts: &[1, 8], pairs: 4, extended: 6 };

    pub(super) const FULL: BenchForm = BenchForm { name: "full", streams: "1,4,8,16", counts: &[1, 4, 8, 16], pairs: 6, extended: 10 };

    pub fn new(workspace: Workspace, quick: bool, control: bool, candidate: String) -> Self {
        Self { workspace, quick, control, candidate }
    }

    pub fn load(&self) -> Result<(), CheckError> {
        self.wait()?;
        let binary = if self.control { Self::BINARY_A } else { &self.candidate };
        ParityLiveCommand::compare_binaries(&self.workspace, "tools/parity/http_parity.py", binary, &["--load"])
    }

    pub fn run(&self) -> Result<(), CheckError> {
        let form = if self.quick { &Self::QUICK } else { &Self::FULL };
        let models = LocalModels::read(&self.workspace)?;
        Machine::new(&self.workspace).refuse_busy()?;
        let mut out = std::io::stdout();
        let binaries = [Self::BINARY_A, if self.control { Self::BINARY_A } else { &self.candidate }];
        let mut prefixes = Vec::new();
        for (label, binary) in ["A", "B"].into_iter().zip(binaries) {
            let bytes = fs::read(self.workspace.path(binary)).or_fail(|| format!("cannot read {binary}\nfix: run `make release` for B; A is built at S0."))?;
            let prefix: String = LogitsCommand::sha256(&bytes).chars().take(Self::SHA_PREFIX).collect();
            writeln!(out, "bench-ab: {label} = {binary}, sha256 {prefix}").or_fail(|| String::from("cannot write to stdout"))?;
            prefixes.push(prefix);
        }
        let folder = self.workspace.path(BUILD_DIRECTORY).join(Self::OUTPUT);
        fs::create_dir_all(&folder).or_fail(|| format!("cannot create {}", folder.display()))?;
        writeln!(
            out,
            "bench-ab: {} form{}, streams {}, {} tokens, {} pairs in alternating order ({} when a ratio is within {} of {})",
            form.name,
            if self.control { " (control: A against A)" } else { "" },
            form.streams,
            Self::TOKENS,
            form.pairs,
            form.extended,
            BenchComparison::MARGIN,
            BenchComparison::LIMIT
        )
        .or_fail(|| String::from("cannot write to stdout"))?;
        let mut reference_output = None;
        for binary in binaries {
            self.bench(binary, form, &models, &folder)?;
            if !self.quick {
                self.probe(binary, &models, &mut reference_output)?;
            }
        }
        writeln!(out, "bench-ab: warm-up runs done").or_fail(|| String::from("cannot write to stdout"))?;
        let mut runs: [Vec<Vec<BenchPoint>>; 2] = [Vec::new(), Vec::new()];
        let mut samples: [Vec<Probe>; 2] = [Vec::new(), Vec::new()];
        let (comparisons, probes) = loop {
            let order = if runs[0].len().is_multiple_of(2) { [0, 1] } else { [1, 0] };
            for side in order {
                runs[side].push(self.bench(binaries[side], form, &models, &folder)?);
                if !self.quick {
                    samples[side].push(self.probe(binaries[side], &models, &mut reference_output)?);
                }
            }
            let pair: Vec<String> =
                runs.iter().flat_map(|side| side.last().into_iter().flatten()).map(|point| format!("{:.2}", point.tokens_per_second())).collect();
            let ratios: Vec<String> = runs[0]
                .last()
                .zip(runs[1].last())
                .map_or_default(|(a, b)| BenchComparison::pair_ratios(a, b))
                .iter()
                .map(|ratio| format!("{ratio:.4}"))
                .collect();
            let ran = if order[0] == 0 { "AB" } else { "BA" };
            writeln!(out, "bench-ab: pair {} ({ran}): tok/s A then B at streams {}: {}; B/A {}", runs[0].len(), form.streams, pair.join(" "), ratios.join(" "))
                .or_fail(|| String::from("cannot write to stdout"))?;
            if runs[0].len() < form.pairs {
                continue;
            }
            let comparisons = Self::compare(form, &runs);
            let probes = Probe::compare(&samples);
            if form.complete(runs[0].len(), comparisons.iter().any(BenchComparison::close) || probes.iter().any(ProbeComparison::close)) {
                break (comparisons, probes);
            }
        };
        writeln!(out, "{}", BenchComparison::HEADER).or_fail(|| String::from("cannot write to stdout"))?;
        for comparison in &comparisons {
            writeln!(out, "{}", comparison.row()).or_fail(|| String::from("cannot write to stdout"))?;
        }
        writeln!(out, "bench-ab: the verdict reads B/A, the ratio of the medians; pairs B/A is the median of the ratios of the pairs")
            .or_fail(|| String::from("cannot write to stdout"))?;
        for probe in &probes {
            writeln!(out, "bench-ab: {}", probe.row()).or_fail(|| String::from("cannot write to stdout"))?;
        }
        let mut failures: Vec<String> = comparisons
            .iter()
            .filter(|comparison| !comparison.passes())
            .map(|comparison| format!("streams {}: B/A {:.4}", comparison.streams(), comparison.ratio()))
            .collect();
        failures.extend(probes.iter().filter(|probe| !probe.passes()).map(ProbeComparison::row));
        let pass = failures.is_empty();
        Self::append(
            &folder,
            &BenchAbRecord {
                unix_time: Self::unix_time()?,
                form: form.name,
                a: &prefixes[0],
                b: &prefixes[1],
                control: self.control,
                pairs: runs[0].len(),
                pass,
                comparisons: &comparisons,
                probes: &probes,
                samples: &samples,
            },
        )?;
        if !pass {
            let (what, fix) = if self.control {
                ("the control fails, so the machine is too noisy for G6", "measure G6 when the machine is idle")
            } else {
                ("G6 fails", "find the change that slows the hot path")
            };
            return Err(CheckError::new(format!(
                "bench-ab: {what}: outside the limits at {}\nfix: {fix}; the runs are in {}/{}/{}.",
                failures.join(", "),
                BUILD_DIRECTORY,
                Self::OUTPUT,
                Self::RESULTS
            )));
        }
        let what = if self.control { "the control" } else { "G6" };
        writeln!(out, "bench-ab: {what} {} form passes after {} pairs", form.name, runs[0].len()).or_fail(|| String::from("cannot write to stdout"))
    }

    fn wait(&self) -> Result<(), CheckError> {
        let machine = Machine::new(&self.workspace);
        // A quatuor process fails the run at once, before and after the wait.
        machine.refuse_busy()?;
        machine.wait_calm(&mut std::io::stdout())?;
        machine.refuse_busy()?;

        Ok(())
    }

    /// One short speculative request times startup. A second run reads the long prompt
    /// and reports the time spent encoding each target-only cycle.
    fn probe(&self, binary: &str, models: &LocalModels, reference: &mut Option<[String; 2]>) -> Result<Probe, CheckError> {
        self.wait()?;
        let program = self.workspace.path(binary);
        let start = Instant::now();
        let first = self.workspace.run(&program, &["run", "--target", models.target(), "--draft", models.draft(), "--max-tokens", "1", "Hi"])?;
        let elapsed = start.elapsed().as_secs_f64();
        if !first.success() {
            return Err(CheckError::new(first.printed()));
        }
        let mut text = self.workspace.read("tests/recordings/v1/inputs/prompt-f.txt")?;
        text.push_str(" Give the answer in simple English.");
        self.wait()?;
        let long = self.workspace.run(program, &["run", "--target", models.target(), "--chat", "--context", "5120", "--max-tokens", "128", &text])?;
        if !long.success() {
            return Err(CheckError::new(long.printed()));
        }
        let output = [first.stdout().to_owned(), long.stdout().to_owned()];
        if reference.get_or_insert_with(|| output.clone()) != &output {
            return Err(CheckError::new(format!("bench-ab: {binary} generated different text from V1 for the startup or long prompt")));
        }
        Probe::read(elapsed, long.stderr())
    }

    /// One `bench` run of `binary`: one point per stream count of the form, read from its journal.
    fn bench(&self, binary: &str, form: &BenchForm, models: &LocalModels, folder: &Path) -> Result<Vec<BenchPoint>, CheckError> {
        self.wait()?;
        let journal = folder.join("journal.jsonl");
        if journal.exists() {
            fs::remove_file(&journal).or_fail(|| format!("cannot remove {}", journal.display()))?;
        }
        let path = journal.to_str().or_fail(|| format!("{} is not UTF-8", journal.display()))?;
        let args = ["bench", "--target", models.target(), "--draft", models.draft(), "--streams", form.streams, "--tokens", Self::TOKENS, "--journal", path];
        let output = self.workspace.run(self.workspace.path(binary), &args)?;
        if !output.success() {
            return Err(CheckError::new(format!("{binary} {} failed:\n{}", args.join(" "), output.printed())));
        }
        let points = BenchPoint::parse_journal(&fs::read_to_string(&journal).or_fail(|| format!("cannot read {}", journal.display()))?)?;
        let streams: Vec<usize> = points.iter().map(BenchPoint::streams).collect();
        if streams != form.counts {
            return Err(CheckError::new(format!("{binary} measured the stream counts {streams:?}, expected {:?}", form.counts)));
        }
        Ok(points)
    }

    /// The comparison at each stream count, from each binary's runs.
    fn compare(form: &BenchForm, runs: &[Vec<Vec<BenchPoint>>; 2]) -> Vec<BenchComparison> {
        let at = |side: &[Vec<BenchPoint>], index: usize| -> Vec<BenchPoint> { side.iter().filter_map(|run| run.get(index).copied()).collect() };
        form.counts.iter().enumerate().map(|(index, streams)| BenchComparison::new(*streams, &at(&runs[0], index), &at(&runs[1], index))).collect()
    }

    fn unix_time() -> Result<u64, CheckError> {
        Ok(SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).or_fail(|| String::from("the clock is before 1970"))?.as_secs())
    }

    fn append(folder: &Path, record: &BenchAbRecord<'_>) -> Result<(), CheckError> {
        let path = folder.join(Self::RESULTS);
        let line = serde_json::to_string(record).or_fail(|| String::from("cannot write the bench-ab record"))?;
        let mut file = OpenOptions::new().create(true).append(true).open(&path).or_fail(|| format!("cannot open {}", path.display()))?;
        writeln!(file, "{line}").or_fail(|| format!("cannot write {}", path.display()))?;
        writeln!(std::io::stdout(), "bench-ab: results appended to {}/{}/{}", BUILD_DIRECTORY, Self::OUTPUT, Self::RESULTS)
            .or_fail(|| String::from("cannot write to stdout"))
    }
}
