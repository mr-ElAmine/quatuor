use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use crate::check::check_error_types::{CheckError, Checked};

/// Keep only complete five-second windows while the measured workload runs.
pub struct FluidityProbe {
    command: Command,
    child: Option<Child>,
    started: Instant,
    windows: usize,
}

impl FluidityProbe {
    pub fn new(binary: &str, log: &Path) -> Self {
        let mut command = Command::new(binary);
        command.args(["lab", "fluidity", "--seconds", "5", "--interval", "16", "--journal"]).arg(log).stdout(Stdio::null());
        Self { command, child: None, started: Instant::now(), windows: 0 }
    }

    pub fn sample(&mut self) -> Checked {
        if let Some(child) = &mut self.child {
            let Some(status) = child.try_wait()? else {
                return CheckError::require(self.started.elapsed().as_secs() < 30, "GPU probe timed out");
            };
            self.child = None;
            CheckError::require(status.success(), format!("GPU probe ended with {status}"))?;
            self.windows += 1;
        }
        self.started = Instant::now();
        self.child = Some(self.command.spawn()?);
        Ok(())
    }

    pub fn stop(&mut self) -> Checked<usize> {
        if let Some(mut child) = self.child.take() {
            if child.try_wait()?.is_none() {
                child.kill()?;
            }
            child.wait()?;
        }
        Ok(self.windows)
    }
}

impl Drop for FluidityProbe {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            drop(writeln!(std::io::stderr(), "failed to stop probe: {error}"));
        }
    }
}
