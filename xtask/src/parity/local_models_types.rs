use serde::Deserialize;

use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

/// `local.toml`: the model folders of this machine, ignored by git.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalModels {
    target: String,
    draft: String,
}

impl LocalModels {
    const FILE: &str = "local.toml";

    pub(super) fn new(target: String, draft: String) -> Self {
        Self { target, draft }
    }

    pub fn read(workspace: &Workspace) -> Result<Self, CheckError> {
        if !workspace.path(Self::FILE).is_file() {
            return Err(CheckError::new(format!(
                "{} is missing\nfix: create it at the root with the lines `target = \"<folder of the target GGUF shards>\"` and `draft = \"<folder of the draft>\"`; git ignores it.",
                Self::FILE
            )));
        }
        workspace.toml(Self::FILE)
    }

    /// The folder of the target GGUF shards.
    pub fn target(&self) -> &str {
        &self.target
    }

    /// The folder of the draft.
    pub fn draft(&self) -> &str {
        &self.draft
    }
}
