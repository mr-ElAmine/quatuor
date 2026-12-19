use std::path::PathBuf;

use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// A step that runs one tool and fails when the tool fails.
pub struct ToolCheck {
    name: &'static str,
    program: ToolProgram,
    args: &'static [&'static str],
    fix: &'static str,
}

/// Where a tool comes from.
pub enum ToolProgram {
    /// `cargo` and its toolchain, from PATH.
    Cargo,
    /// A pinned binary of `.cache/tools/bin`.
    Pinned(&'static str),
}

impl ToolCheck {
    pub const fn new(name: &'static str, program: ToolProgram, args: &'static [&'static str], fix: &'static str) -> Self {
        Self { name, program, args, fix }
    }
}

impl CheckInterface for ToolCheck {
    fn name(&self) -> &'static str {
        self.name
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let program = match self.program {
            ToolProgram::Cargo => PathBuf::from("cargo"),
            ToolProgram::Pinned(name) => workspace.tool(name),
        };
        let output = workspace.run(&program, self.args)?;
        if output.success() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!("{}\nfix: {}", output.printed().trim_end(), self.fix)))
    }
}
