use std::fs;
use std::io::Write;
use std::process::Command;
use std::time::{Instant, SystemTime};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::bench::bench_ab_command::BenchAbCommand;
use crate::bench::bench_point_types::{BenchPoint, BenchSide};
use crate::bench::fluidity_probe_types::FluidityProbe;
use crate::bench::machine_types::Machine;
use crate::check::check_constants::BUILD_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::parity::local_models_types::LocalModels;

/// One warm-up and all the measured runs share a single resident model.
pub struct SteadyCommand;

#[derive(Deserialize)]
struct ProbeWindow {
    result: ProbeResult,
}

#[derive(Deserialize)]
struct ProbeResult {
    probes: u64,
    p99: f64,
    max: f64,
    over_frame_percent: f64,
}

impl SteadyCommand {
    const STREAMS: usize = 16;

    pub fn run(workspace: &Workspace, binary: &str, runs: u16, utility: bool) -> Result<(), CheckError> {
        let models = LocalModels::read(workspace)?;
        let machine = Machine::new(workspace);
        machine.wait_for_memory()?;
        let timestamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).or_fail(|| String::from("invalid system clock"))?.as_nanos();
        let folder = workspace.path(BUILD_DIRECTORY).join("benchmarks").join(format!("steady-{timestamp}"));
        fs::create_dir_all(&folder).or_fail(|| format!("cannot create {}", folder.display()))?;
        writeln!(std::io::stdout(), "{}", folder.display()).or_fail(|| String::from("cannot print benchmark folder"))?;
        let journal = folder.join("bench.jsonl");
        let probe_log = folder.join("fluidity.jsonl");
        let log = fs::File::create(folder.join("result.log")).or_fail(|| String::from("cannot create benchmark log"))?;
        let mut command = if utility {
            let mut task = Command::new("/usr/sbin/taskpolicy");
            task.args(["-c", "utility", binary]);
            task
        } else {
            Command::new(binary)
        };
        let streams = vec![Self::STREAMS.to_string(); usize::from(runs) + 1].join(",");
        command
            .args(["bench", "--target", models.target(), "--draft", models.draft(), "--streams", &streams, "--tokens", BenchAbCommand::TOKENS, "--journal"])
            .arg(&journal)
            .stderr(log.try_clone().or_fail(|| String::from("cannot share benchmark log"))?)
            .stdout(log);
        let mut probe = FluidityProbe::new(binary, &probe_log);
        let mut peak = 0;
        let mut before = None;
        let start = Instant::now();
        let run = machine.supervise(&mut command, || {
            let pressure = machine.pressure()?;
            if before.is_none() {
                if start.elapsed().as_secs() > 300 {
                    return Err(CheckError::new(String::from("warm-up exceeded 300 seconds")));
                }
                if !journal.try_exists().or_fail(|| String::from("cannot locate benchmark journal"))? || !workspace.read(&journal)?.contains('\n') {
                    return Ok(());
                }
                before = Some(Self::swapouts(workspace)?);
            }
            peak = peak.max(pressure);
            CheckError::require(start.elapsed().as_secs() <= 1200, "benchmark timed out")?;
            probe.sample()
        });
        run?;
        let windows = probe.stop()?;
        let swap = Self::swapouts(workspace)?.checked_sub(before.or_fail(|| String::from("no warm-up"))?).or_fail(|| String::from("invalid swap counter"))?;
        let mut summary = Self::summarize(&workspace.read(&journal)?, runs, &workspace.read(&probe_log)?, windows)?;
        summary["system_swapout_bytes"] = json!(swap);
        summary["peak_pressure_level"] = json!(peak);
        summary["binary"] = json!(binary);
        summary["utility"] = json!(utility);
        let text = serde_json::to_string_pretty(&summary).or_fail(|| String::from("cannot serialize benchmark"))?;
        fs::write(folder.join("summary.json"), format!("{text}\n")).or_fail(|| String::from("cannot save benchmark"))?;
        writeln!(
            std::io::stdout(),
            "16 streams, {runs} runs: {:.2} tokens/s (median), {} at or above 250",
            summary["median"].as_f64().or_fail(|| String::from("invalid median"))?,
            summary["at_least_250"]
        )
        .or_fail(|| String::from("cannot print benchmark"))
    }

    pub fn swapouts(workspace: &Workspace) -> Result<u64, CheckError> {
        let result = workspace.run("vm_stat", &[])?;
        Self::swap_bytes(result.stdout()).or_fail(|| format!("cannot read swap counter: {}", result.printed()))
    }

    pub(super) fn swap_bytes(text: &str) -> Option<u64> {
        let (_, tail) = text.split_once("page size of ")?;
        let size = tail.split_whitespace().next()?.parse::<u64>().ok()?;
        let pages = text.lines().find_map(|line| line.strip_prefix("Swapouts:"))?.trim().trim_end_matches('.').parse().ok()?;
        size.checked_mul(pages)
    }

    pub(super) fn summarize(journal: &str, runs: u16, probes: &str, windows: usize) -> Result<Value, CheckError> {
        let points = BenchPoint::parse_journal(journal)?;
        let (warm, timed) = points.split_first().or_fail(|| String::from("missing warm-up"))?;
        let work = warm.work;
        if timed.len() != usize::from(runs)
            || work.tokens_per_stream.to_string() != BenchAbCommand::TOKENS
            || points.iter().any(|point| point.streams() != Self::STREAMS || point.work != work || point.tokens_per_second() <= 0.0)
        {
            return Err(CheckError::new(String::from("incomplete or inconsistent 16-stream benchmark")));
        }
        let rates: Vec<_> = timed.iter().map(BenchPoint::tokens_per_second).collect();
        let mut result = Self::probes(probes, windows)?;
        result["warmup"] = json!(warm.tokens_per_second());
        result["median"] = json!(BenchSide::median(&rates));
        result["at_least_250"] = json!(rates.iter().filter(|&&rate| rate >= 250.0).count());
        result["rates"] = json!(rates);
        result["cycles"] = json!(work.cycles);
        result["generated_per_run"] = json!((work.tokens_per_stream_cycle * Self::STREAMS as f64 * work.cycles as f64).round() as u64);
        result["threshold"] = json!(work.threshold);
        Ok(result)
    }

    pub fn probes(probes: &str, windows: usize) -> Result<Value, CheckError> {
        let mut count = 0;
        let mut over_frame = 0;
        let mut worst = 0.0_f64;
        let mut max = 0.0_f64;
        let mut lines = probes.lines();
        for _ in 0..windows {
            let line = lines.next().or_fail(|| String::from("missing GPU probe window"))?;
            let window = serde_json::from_str::<ProbeWindow>(line).or_fail(|| String::from("invalid GPU probe"))?.result;
            count += window.probes;
            over_frame += (window.over_frame_percent * window.probes as f64 / 100.0).round() as u64;
            worst = worst.max(window.p99);
            max = max.max(window.max);
        }
        if count == 0 {
            return Err(CheckError::new(String::from("no complete GPU probe during timed runs")));
        }
        Ok(json!({"windows":windows,"probes":count,"worst_p99_ms":worst,"max_ms":max,"over_frame":over_frame}))
    }
}
