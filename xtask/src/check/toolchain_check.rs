use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::tools_types::ToolsFile;
use crate::check::workspace_types::Workspace;

/// The toolchain and the tool binaries are the versions `xtask/tools.toml` pins.
pub struct ToolchainCheck;

impl ToolchainCheck {
    /// The version a tool printed: its first line holds the pin as one word.
    fn compare(name: &str, printed: &str, pin: &str) -> Result<(), CheckError> {
        let first = printed.lines().find(|line| !line.trim().is_empty()).unwrap_or_default();
        if first.split_whitespace().any(|word| word == pin) {
            return Ok(());
        }
        Err(CheckError::new(format!(
            "{name} prints \"{}\", but {} pins {pin}.\nfix: install the pinned version, or update the pin in its own commit.",
            first.trim(),
            ToolsFile::PATH
        )))
    }
}

impl CheckInterface for ToolchainCheck {
    fn name(&self) -> &'static str {
        "toolchain"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let pins: ToolsFile = workspace.toml(ToolsFile::PATH)?;
        for (name, command, pin) in pins.toolchain() {
            let (program, args) = command.split_first().or_fail(|| format!("no command prints the version of {name}"))?;
            let output = workspace.run(program, args)?;
            Self::compare(name, &output.printed(), pin)?;
        }
        for (name, pin) in pins.tools() {
            let output = workspace.run(workspace.tool(name), &["--version"])?;
            Self::compare(name, &output.printed(), pin)?;
        }
        Ok(Vec::new())
    }
}
