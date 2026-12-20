use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

/// `cargo xtask manifests` (`make manifests`, §11.4): the ignored tests `generate_target_manifest` and
/// `generate_draft_manifest` write `tests/model/target.manifest.json` and `tests/model/draft.manifest.json` from the
/// models of `local.toml`, then check that the manifest mocks read the models as their services do.
pub struct ManifestsCommand {
    workspace: Workspace,
}

impl ManifestsCommand {
    /// The name prefix of the generators; `cargo xtask live` skips them.
    pub const PREFIX: &str = "generate_";

    /// The arguments of `cargo`: the generators only, one at a time.
    const ARGS: [&str; 7] = ["test", "--workspace", "--release", "--", "--ignored", "--test-threads=1", Self::PREFIX];

    pub fn new(workspace: Workspace) -> Self {
        Self { workspace }
    }

    pub fn run(&self) -> Result<(), CheckError> {
        if self.workspace.stream("cargo", &Self::ARGS)? {
            return Ok(());
        }
        Err(CheckError::new(format!(
            "manifests: `cargo {}` failed\nfix: local.toml must name the target and draft folders; the output is above.",
            Self::ARGS.join(" ")
        )))
    }
}
