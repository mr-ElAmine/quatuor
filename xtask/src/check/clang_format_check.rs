use std::path::Path;
use std::path::PathBuf;

use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// The Metal sources keep the format of `.clang-format` (§12.2): `clang-format --dry-run --Werror` on
/// `kernels/**/*.{metal,h}`. clang-format is Xcode's, reached through `xcrun`; the toolchain step checks its version.
pub struct ClangFormatCheck;

impl ClangFormatCheck {
    /// The folder of the Metal sources, from the root.
    const KERNELS: &str = "kernels";

    /// The extensions of the Metal sources and headers.
    const EXTENSIONS: [&str; 2] = ["metal", "h"];

    /// The Metal sources among the workspace's files.
    pub fn sources(files: &[PathBuf]) -> Vec<&Path> {
        files
            .iter()
            .filter(|path| path.starts_with(Self::KERNELS) && path.extension().is_some_and(|ext| Self::EXTENSIONS.iter().any(|known| ext == *known)))
            .map(PathBuf::as_path)
            .collect()
    }
}

impl CheckInterface for ClangFormatCheck {
    fn name(&self) -> &'static str {
        "clang-format"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let files = workspace.files()?;
        let sources: Vec<String> = Self::sources(&files).iter().map(|path| path.to_string_lossy().into_owned()).collect();
        let mut args = vec!["clang-format", "--dry-run", "--Werror"];
        args.extend(sources.iter().map(String::as_str));
        let output = workspace.run("xcrun", &args)?;
        if output.success() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!("{}\nfix: run `make fmt`.", output.printed().trim_end())))
    }
}
