use std::io::Write;
use std::process::Command;

use crate::bench::machine_types::Machine;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::parity::local_models_types::LocalModels;

/// A local server using the same model paths as the live checks.
pub struct ServeCommand;

impl ServeCommand {
    pub(super) fn command(binary: &str, models: &LocalModels, port: Option<u16>) -> Command {
        let mut command = Command::new(binary);
        command.args(["serve", "--target", models.target(), "--draft", models.draft(), "--slots", "16", "--context", "5120"]);
        if let Some(port) = port {
            command.arg("--port").arg(port.to_string());
        }
        command
    }

    pub fn run(workspace: &Workspace, binary: &str, port: Option<u16>) -> Result<(), CheckError> {
        let models = LocalModels::read(workspace)?;
        let machine = Machine::new(workspace);
        let mut command = Self::command(binary, &models, port);
        machine.wait_for_memory()?;
        let mut previous = 1;
        machine.supervise(&mut command, || {
            let level = machine.pressure()?;
            if level != previous {
                writeln!(std::io::stderr(), "Memory pressure level {level}").or_fail(|| String::from("cannot report memory pressure"))?;
                previous = level;
            }
            Ok(())
        })
    }
}
