use std::fs;
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command};
use std::thread;
use std::time::{Duration, Instant};

use crate::bench::machine_types::Machine;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::client_types::Client;
use crate::parity::local_models_types::LocalModels;

/// Own only the server started by this run, including on an error path.
pub struct Server {
    child: Child,
}

impl Server {
    pub const PORT: u16 = 18088;
    pub const ADDRESS: (&str, u16) = ("127.0.0.1", Self::PORT);

    pub fn command(binary: &str, models: &LocalModels, slots: u8, utility: bool) -> Command {
        let mut command = if utility {
            let mut task = Command::new("/usr/sbin/taskpolicy");
            task.args(["-c", "utility", binary]);
            task
        } else {
            Command::new(binary)
        };
        command.args(["serve", "--target", models.target(), "--draft", models.draft(), "--slots", &slots.to_string(), "--port", &Self::PORT.to_string()]);
        if slots == 16 {
            command.args(["--context", "5120"]);
        }
        command
    }

    pub fn start(workspace: &Workspace, command: &mut Command, log: &Path, mut on_start: impl FnMut(u32) -> Checked) -> Checked<Self> {
        Machine::new(workspace).refuse_busy()?;
        CheckError::require(TcpStream::connect(Self::ADDRESS).is_err(), format!("port {} is busy", Self::PORT))?;
        let file = fs::File::create(log).or_fail(|| format!("cannot create {}", log.display()))?;
        let child = command.current_dir(workspace.path(".")).stderr(file.try_clone()?).stdout(file).spawn().or_fail(|| format!("cannot run {command:?}"))?;
        let mut server = Self { child };
        let now = Instant::now();
        loop {
            on_start(server.id())?;
            if server.child.try_wait()?.is_some() || now.elapsed().as_secs() > 600 {
                return Err(CheckError::new(format!("server unavailable, see {}", log.display())));
            }
            if TcpStream::connect(Self::ADDRESS).is_ok() {
                return Ok(server);
            }
            thread::sleep(Duration::from_secs(1));
        }
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn check(workspace: &Workspace, binary: &str, folder: &Path, job: impl FnOnce(&Client) -> Checked + Send) -> Checked {
        let machine = Machine::new(workspace);
        let models = LocalModels::read(workspace)?;
        machine.wait_for_memory()?;
        fs::create_dir_all(folder)?;
        let mut command = Self::command(binary, &models, 4, false);
        let mut server = Self::start(workspace, &mut command, &folder.join("server.log"), |_| machine.pressure().map(drop))?;
        server.monitor(|| job(&Client::chat(Self::PORT)), || machine.pressure().map(drop))
    }

    pub fn monitor<T: Send>(&mut self, job: impl FnOnce() -> Checked<T> + Send, mut sample: impl FnMut() -> Checked) -> Checked<T> {
        thread::scope(|scope| {
            let task = scope.spawn(job);
            let start = Instant::now();
            while !task.is_finished() {
                let check = if start.elapsed().as_secs() > 900 { Err(CheckError::new(String::from("server test exceeded 900 seconds"))) } else { sample() };
                if let Err(error) = check {
                    self.stop()?;
                    drop(task.join().map_err(|_| CheckError::new(String::from("client thread failed during shutdown")))?);
                    return Err(error);
                }
                thread::sleep(Duration::from_millis(250));
            }
            task.join().map_err(|_| CheckError::new(String::from("client thread failed")))?
        })
    }

    fn stop(&mut self) -> Checked {
        if self.child.try_wait()?.is_none() {
            self.child.kill()?;
        }
        self.child.wait()?;
        Ok(())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            drop(writeln!(std::io::stderr(), "failed to stop local test server: {error}"));
        }
    }
}
