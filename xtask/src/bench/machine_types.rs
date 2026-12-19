use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

/// The machine that a GPU run needs: no other `quatuor` process on the GPU.
pub struct Machine<'a> {
    workspace: &'a Workspace,
}

impl<'a> Machine<'a> {
    pub fn new(workspace: &'a Workspace) -> Self {
        Self { workspace }
    }

    /// GPU work is serialized: refuses while a `quatuor` process runs.
    pub fn refuse_busy(&self) -> Result<(), CheckError> {
        let pids = self.running("quatuor")?;
        if pids.is_empty() {
            return Ok(());
        }
        Err(CheckError::new(format!("a quatuor process runs (pid {})\nfix: wait until it ends; the GPU runs one quatuor process at a time.", pids.join(", "))))
    }

    /// The pids of the processes named exactly `name`.
    fn running(&self, name: &str) -> Result<Vec<String>, CheckError> {
        let found = self.workspace.run("pgrep", &["-x", name])?;
        Ok(found.stdout().lines().map(str::to_owned).collect())
    }
}
