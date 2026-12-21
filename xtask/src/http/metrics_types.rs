use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use regex::Regex;
use serde_json::{Value, json};

use crate::bench::fluidity_probe_types::FluidityProbe;
use crate::bench::machine_types::Machine;
use crate::bench::steady_command::SteadyCommand;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;

pub struct Metrics<'a> {
    workspace: &'a Workspace,
    probe: FluidityProbe,
    log: PathBuf,
    before: u64,
    memory: bool,
    last: Option<Instant>,
    peak: u8,
    footprints: Vec<(u64, u64, u8)>,
}

impl<'a> Metrics<'a> {
    pub fn new(workspace: &'a Workspace, binary: &str, folder: &Path, name: &str, memory: bool) -> Checked<Self> {
        let log = folder.join(format!("{name}.jsonl"));
        Ok(Self {
            workspace,
            probe: FluidityProbe::new(binary, &log),
            log,
            before: SteadyCommand::swapouts(workspace)?,
            memory,
            last: None,
            peak: 0,
            footprints: Vec::new(),
        })
    }

    pub fn sample(&mut self, pid: u32, phase: &str) -> Checked {
        if self.last.is_some_and(|time| time.elapsed() < Duration::from_secs(1)) {
            return Ok(());
        }
        self.last = Some(Instant::now());
        let level = Machine::new(self.workspace).pressure()?;
        self.peak = self.peak.max(level);
        if !self.memory && matches!(phase, "startup" | "warmup") {
            return Ok(());
        }
        self.probe.sample()?;
        if self.memory {
            let out = self.workspace.run("footprint", &["-f", "bytes", "--noCategories", &pid.to_string()])?;
            let read = |field: &str| out.stdout().split_once(field).and_then(|(_, tail)| tail.split_whitespace().next()?.parse::<u64>().ok());
            let bytes = read("phys_footprint:").or_fail(|| format!("cannot sample process {pid}"))?;
            let peak = read("phys_footprint_peak:").unwrap_or(bytes);
            self.footprints.push((bytes, peak, level));
            let time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).or_fail(|| String::from("invalid clock"))?.as_secs_f64();
            let mut file = fs::OpenOptions::new().create(true).append(true).open(self.log.with_file_name("memory.jsonl"))?;
            writeln!(file, "{}", json!({"time":time,"phase":phase,"footprint":bytes,"footprint_peak":peak,"pressure":level}))?;
        }
        Ok(())
    }

    pub fn finish(mut self, required: bool) -> Checked<Value> {
        let windows = self.probe.stop()?;
        let mut report = if !required && windows == 0 { json!({"windows":0}) } else { SteadyCommand::probes(&fs::read_to_string(&self.log)?, windows)? };
        report["system_swapout_bytes"] = json!(SteadyCommand::swapouts(self.workspace)?.saturating_sub(self.before));
        report["peak_pressure_level"] = json!(self.peak);
        if self.memory {
            CheckError::require(!self.footprints.is_empty(), "no memory samples")?;
            report["samples"] = json!(self.footprints.len());
            report["peak_footprint_bytes"] = json!(self.footprints.iter().map(|x| x.0).max());
            report["process_high_water_bytes"] = json!(self.footprints.iter().map(|x| x.1).max());
            report["warning_samples"] = json!(self.footprints.iter().filter(|x| x.2 == 2).count());
        }
        Ok(report)
    }

    fn system(workspace: &Workspace, pid: Option<&str>) -> Checked<[Option<f64>; 4]> {
        let read = |command: &str, args: &[&str], pattern: &str| -> Checked<Option<f64>> {
            let output = workspace.run(command, args)?;
            Ok(Regex::new(pattern)?.captures(output.stdout()).and_then(|c| c[1].parse().ok()))
        };
        let gpu = read("ioreg", &["-r", "-d", "1", "-c", "IOAccelerator"], r#""Device Utilization %"=(\d+)"#)?;
        let swap = read("sysctl", &["-n", "vm.swapusage"], r"used = ([\d.]+)M")?.map(|v| v / 1024.0);
        let power = read("ioreg", &["-rn", "AppleSmartBattery"], r#""SystemLoad"=(\d+)"#)?.map(|v| v / 1000.0);
        let bytes =
            if let Some(id) = pid { read("footprint", &["-f", "bytes", "--noCategories", id], r"phys_footprint:\s+(\d+) B")?.map(|v| v / 1e9) } else { None };
        Ok([gpu, swap, bytes, power])
    }

    pub fn measure<T: Send>(workspace: &Workspace, sample: bool, job: impl FnOnce() -> Checked<T> + Send) -> Checked<(T, f64, Option<Value>)> {
        let timed = || {
            let start = Instant::now();
            let response = job()?;
            Ok::<_, CheckError>((response, start.elapsed().as_secs_f64()))
        };
        if !sample {
            let (value, seconds) = timed()?;
            return Ok((value, seconds, None));
        }
        let pids = workspace.run("pgrep", &["-x", "quatuor"])?;
        let before = SteadyCommand::swapouts(workspace)?;
        let mut samples = Vec::new();
        let (value, seconds) = thread::scope(|scope| -> Checked<_> {
            let handle = scope.spawn(timed);
            while !handle.is_finished() {
                samples.push(Self::system(workspace, pids.stdout().lines().next())?);
                thread::sleep(Duration::from_secs(1));
            }
            handle.join().map_err(|_| CheckError::new(String::from("load worker failed")))?
        })?;
        let mut summary = json!({"swapped_out_gigabytes":SteadyCommand::swapouts(workspace)?.saturating_sub(before) as f64/1e9});
        for (i, key) in ["gpu_percent", "swap_gigabytes", "footprint_gigabytes", "system_watts"].iter().enumerate() {
            let values: Vec<_> = samples.iter().filter_map(|row| row[i]).collect();
            if let Some(peak) = values.iter().copied().max_by(f64::total_cmp) {
                summary[*key] = json!({"mean":values.iter().sum::<f64>()/values.len() as f64,"max":peak});
            }
        }
        Ok((value, seconds, Some(summary)))
    }
}
