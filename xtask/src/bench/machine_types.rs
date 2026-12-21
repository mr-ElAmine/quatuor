use std::fmt;
use std::io::Write;
use std::process::Command;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use rustix::fs::statvfs;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

/// The machine that a GPU run needs: no other GPU process of the project and, for a throughput measure, a calm
/// machine. On a loaded machine (load average 3 to 11), V1 against itself failed the 0.99 limit of G6 (0.881).
pub struct Machine<'a> {
    workspace: &'a Workspace,
}

/// One reading of the machine: its 1-minute load average, and the build and GPU processes that run.
pub struct MachineState {
    load: f64,
    builds: Vec<&'static str>,
}

impl<'a> Machine<'a> {
    /// The 1-minute load average of a calm machine stays below this.
    pub const CALM_LOAD: f64 = 2.5;

    /// The processes of a build: a calm machine runs none.
    const BUILDS: [&'static str; 3] = ["rustc", "clippy-driver", "metal"];

    /// The name of the release binary, and the start of a test binary's name (`quatuor-<hash>`).
    const GPU_BINARY: &'static str = "quatuor";

    /// The time between two readings: the machine must be calm at two readings this far apart.
    const PAUSE: Duration = Duration::from_secs(30);

    /// The longest wait for a calm machine, in hours.
    const PATIENCE_HOURS: u64 = 2;

    pub fn new(workspace: &'a Workspace) -> Self {
        Self { workspace }
    }

    /// macOS reports 1 for normal, 2 for warning and 4 for critical pressure.
    pub fn pressure(&self) -> Result<u8, CheckError> {
        let level = self.workspace.run("sysctl", &["-n", "kern.memorystatus_vm_pressure_level"])?;
        if !level.success() {
            return Err(CheckError::new(format!("cannot read memory pressure: {}", level.printed())));
        }
        let disk = statvfs(self.workspace.path(".")).or_fail(|| String::from("cannot read free space on the workspace volume"))?;
        Self::check_resources(level.stdout(), disk.f_bavail.saturating_mul(disk.f_frsize))
    }

    pub(super) fn check_resources(value: &str, free: u64) -> Result<u8, CheckError> {
        if free < 9_000_000_000 {
            return Err(CheckError::new(String::from("less than 9 GB free on the workspace volume")));
        }
        match value.trim() {
            "1" => Ok(1),
            "2" => Ok(2),
            "4" => Err(CheckError::new(String::from("critical memory pressure, stopping quatuor"))),
            text => Err(CheckError::new(format!("unknown memory pressure level: {text}"))),
        }
    }

    /// Allow a warning during a run, but require three normal readings before loading the model.
    pub fn wait_for_memory(&self) -> Result<(), CheckError> {
        self.refuse_busy()?;
        let start = Instant::now();
        let mut ready = 0;
        let mut reported = false;
        while start.elapsed() < Duration::from_secs(60) {
            ready = if self.pressure()? == 1 { ready + 1 } else { 0 };
            if ready == 0 && !reported {
                writeln!(std::io::stderr(), "Waiting up to 60 seconds for normal memory pressure before loading the model")
                    .or_fail(|| String::from("cannot report memory pressure"))?;
                reported = true;
            }
            if ready == 3 {
                return self.refuse_busy();
            }
            thread::sleep(Duration::from_secs(1));
        }
        Err(CheckError::new(String::from("memory pressure did not return to normal within one minute")))
    }

    pub fn supervise(&self, command: &mut Command, mut check: impl FnMut() -> Result<(), CheckError>) -> Result<(), CheckError> {
        let mut child = command.current_dir(self.workspace.path(".")).spawn().or_fail(|| format!("cannot start {command:?}"))?;
        loop {
            if let Some(status) = child.try_wait().or_fail(|| format!("cannot poll {command:?}"))? {
                return if status.success() { Ok(()) } else { Err(CheckError::new(format!("{command:?} ended with {status}"))) };
            }
            if let Err(error) = check() {
                child.kill().or_fail(|| format!("{error}, cannot stop {command:?}"))?;
                child.wait().or_fail(|| format!("{error}, cannot wait for {command:?}"))?;
                return Err(error);
            }
            thread::sleep(Duration::from_secs(1));
        }
    }

    /// GPU work is serialized: refuses while a GPU process of the project runs, the release binary or a test binary.
    pub fn refuse_busy(&self) -> Result<(), CheckError> {
        let pids = self.gpu_processes()?;
        if pids.is_empty() {
            return Ok(());
        }
        Err(CheckError::new(format!("a quatuor process runs (pid {})\nfix: wait until it ends; the GPU runs one quatuor process at a time.", pids.join(", "))))
    }

    /// Whether a process name is a GPU binary of the project, `^quatuor(-[0-9a-f]+)?$`: the release binary, or a test
    /// binary `quatuor-<hash>`, whose name macOS cuts to 16 characters.
    pub fn is_gpu_process(name: &str) -> bool {
        name == Self::GPU_BINARY
            || name
                .strip_prefix(Self::GPU_BINARY)
                .and_then(|rest| rest.strip_prefix('-'))
                .is_some_and(|hash| !hash.is_empty() && hash.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    }

    /// Returns once the machine is calm at two readings `PAUSE` apart; prints each wait, and gives up after
    /// `PATIENCE_HOURS`.
    pub fn wait_calm(&self, out: &mut impl Write) -> Result<(), CheckError> {
        let start = Instant::now();
        let pause = Self::PAUSE.as_secs();
        loop {
            let mut state = self.state()?;
            if state.calm() {
                writeln!(out, "bench-ab: calm ({state}); reading again in {pause} s").or_fail(|| String::from("cannot write to stdout"))?;
                thread::sleep(Self::PAUSE);
                state = self.state()?;
                if state.calm() {
                    return Ok(());
                }
            }
            if start.elapsed() >= Duration::from_secs(Self::PATIENCE_HOURS * 3600) {
                return Err(CheckError::new(format!(
                    "bench-ab: the machine stayed busy for {} hours: {state}\nfix: end the work that loads it (a calm machine has a load average below {} and no build), then run bench-ab again.",
                    Self::PATIENCE_HOURS,
                    Self::CALM_LOAD
                )));
            }
            writeln!(out, "bench-ab: busy ({state}); waiting {pause} s").or_fail(|| String::from("cannot write to stdout"))?;
            thread::sleep(Self::PAUSE);
        }
    }

    fn state(&self) -> Result<MachineState, CheckError> {
        let loads = self.workspace.run("sysctl", &["-n", "vm.loadavg"])?;
        if !loads.success() {
            return Err(CheckError::new(format!("sysctl -n vm.loadavg failed:\n{}", loads.printed())));
        }
        let mut builds = Vec::new();
        for name in Self::BUILDS {
            if !self.running(name)?.is_empty() {
                builds.push(name);
            }
        }
        if !self.gpu_processes()?.is_empty() {
            builds.push(Self::GPU_BINARY);
        }
        Ok(MachineState::new(MachineState::load(loads.stdout())?, builds))
    }

    /// The pids of the processes named exactly `name`.
    fn running(&self, name: &str) -> Result<Vec<String>, CheckError> {
        let found = self.workspace.run("pgrep", &["-x", name])?;
        Ok(found.stdout().lines().map(str::to_owned).collect())
    }

    /// The pids of the GPU processes of the project: `pgrep -l` gives the pid and the name of each process whose name
    /// holds `quatuor`, and `is_gpu_process` keeps the binaries.
    fn gpu_processes(&self) -> Result<Vec<String>, CheckError> {
        let found = self.workspace.run("pgrep", &["-l", Self::GPU_BINARY])?;
        Ok(found
            .stdout()
            .lines()
            .filter_map(|line| line.split_once(' '))
            .filter(|&(_, name)| Self::is_gpu_process(name))
            .map(|(pid, _)| pid.to_owned())
            .collect())
    }
}

impl MachineState {
    pub fn new(load: f64, builds: Vec<&'static str>) -> Self {
        Self { load, builds }
    }

    /// The 1-minute load average: the first number that `sysctl -n vm.loadavg` prints (`{ 1.52 1.83 2.01 }`).
    pub fn load(text: &str) -> Result<f64, CheckError> {
        text.split_whitespace().find_map(|word| word.parse().ok()).or_fail(|| format!("no load average in `{}`", text.trim()))
    }

    /// A load average below `Machine::CALM_LOAD`, no build and no other GPU process.
    pub fn calm(&self) -> bool {
        self.load < Machine::CALM_LOAD && self.builds.is_empty()
    }
}

impl fmt::Display for MachineState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "load {:.2}", self.load)?;
        if !self.builds.is_empty() {
            write!(f, "; running: {}", self.builds.join(", "))?;
        }
        Ok(())
    }
}
