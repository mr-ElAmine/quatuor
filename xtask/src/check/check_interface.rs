use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

/// One step of `cargo xtask check`.
pub trait CheckInterface {
    /// The step's name, as `make check` prints it.
    fn name(&self) -> &'static str;

    /// Runs the step. The notes it returns are printed and do not fail the check.
    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError>;
}
