use crate::bench::machine_types::Machine;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::live::manifests_command::ManifestsCommand;

/// `cargo xtask live` (`make live`, §11.7): every `#[ignore]` test but the manifest generators, on the real GPU and the
/// real models. The tests share the GPU, so they run on one test thread, and not while a `quatuor` process runs.
pub struct LiveCommand {
    workspace: Workspace,
}

impl LiveCommand {
    /// The arguments of `cargo`: the ignored tests only, one at a time, without the generators of `cargo xtask manifests`.
    const ARGS: [&str; 8] = ["test", "--workspace", "--release", "--", "--ignored", "--test-threads=1", "--skip", ManifestsCommand::PREFIX];

    pub fn new(workspace: Workspace) -> Self {
        Self { workspace }
    }

    pub fn run(&self) -> Result<(), CheckError> {
        Machine::new(&self.workspace).refuse_busy()?;
        if self.workspace.stream("cargo", &Self::ARGS)? {
            return Ok(());
        }
        Err(CheckError::new(format!("live: `cargo {}` failed\nfix: make the failing live test pass; its output is above.", Self::ARGS.join(" "))))
    }
}
