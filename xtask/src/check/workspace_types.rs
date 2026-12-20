use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use ignore::WalkBuilder;
use serde::de::DeserializeOwned;

use crate::check::check_constants::TOOLS_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;

/// The repository the checks run on: its root, its files and its tools.
pub struct Workspace {
    root: PathBuf,
}

/// What a tool printed, and whether it succeeded.
pub struct ToolOutput {
    success: bool,
    stdout: String,
    stderr: String,
}

impl Workspace {
    /// The workspace of this xtask: the parent folder of its manifest.
    pub fn locate() -> Result<Self, CheckError> {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = manifest.parent().or_fail(|| format!("{} has no parent folder", manifest.display()))?;
        Ok(Self { root: root.to_path_buf() })
    }

    pub fn path(&self, relative: impl AsRef<Path>) -> PathBuf {
        self.root.join(relative)
    }

    /// A pinned tool binary of `.cache/tools/bin`.
    pub fn tool(&self, name: &str) -> PathBuf {
        self.root.join(TOOLS_DIRECTORY).join(name)
    }

    /// Every file git does not ignore (tracked or not yet added), relative to the root, sorted.
    pub fn files(&self) -> Result<Vec<PathBuf>, CheckError> {
        let mut files = Vec::new();
        let walk = WalkBuilder::new(&self.root).hidden(false).filter_entry(|entry| entry.file_name() != ".git").build();
        for entry in walk {
            let entry = entry.or_fail(|| String::from("cannot list the workspace files"))?;
            if entry.file_type().is_some_and(|kind| kind.is_file()) {
                let relative = entry.path().strip_prefix(&self.root).or_fail(|| format!("{} is outside the workspace", entry.path().display()))?;
                files.push(relative.to_path_buf());
            }
        }
        files.sort();
        Ok(files)
    }

    /// The files of `files()` under one folder, with one extension.
    pub fn files_in(&self, folder: &str, extension: &str) -> Result<Vec<PathBuf>, CheckError> {
        let files = self.files()?;
        Ok(files.into_iter().filter(|path| path.starts_with(folder) && path.extension().is_some_and(|ext| ext == extension)).collect())
    }

    /// A file's text, or `None` when it is not UTF-8 (a binary file).
    pub fn text(&self, relative: &Path) -> Result<Option<String>, CheckError> {
        let bytes = fs::read(self.root.join(relative)).or_fail(|| format!("cannot read {}", relative.display()))?;
        Ok(String::from_utf8(bytes).ok())
    }

    /// A text file that must exist and be UTF-8.
    pub fn read(&self, relative: impl AsRef<Path>) -> Result<String, CheckError> {
        let relative = relative.as_ref();
        fs::read_to_string(self.root.join(relative)).or_fail(|| format!("cannot read {}", relative.display()))
    }

    /// A TOML file of the repository, read into its type.
    pub fn toml<T: DeserializeOwned>(&self, relative: &str) -> Result<T, CheckError> {
        toml::from_str(&self.read(relative)?).or_fail(|| format!("{relative} is invalid"))
    }

    /// Runs a program at the root and captures what it prints.
    pub fn run(&self, program: impl AsRef<OsStr>, args: &[&str]) -> Result<ToolOutput, CheckError> {
        let program = program.as_ref();
        let output =
            Command::new(program).args(args).current_dir(&self.root).output().or_fail(|| format!("cannot run {} {}", program.display(), args.join(" ")))?;
        Ok(ToolOutput {
            success: output.status.success(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }

    /// Runs a program at the root with its output on the terminal, and tells whether it succeeded.
    pub fn stream(&self, program: impl AsRef<OsStr>, args: &[&str]) -> Result<bool, CheckError> {
        let program = program.as_ref();
        let status =
            Command::new(program).args(args).current_dir(&self.root).status().or_fail(|| format!("cannot run {} {}", program.display(), args.join(" ")))?;
        Ok(status.success())
    }
}

impl ToolOutput {
    pub fn success(&self) -> bool {
        self.success
    }

    pub fn stdout(&self) -> &str {
        &self.stdout
    }

    pub fn stderr(&self) -> &str {
        &self.stderr
    }

    /// stdout then stderr, for a failure message.
    pub fn printed(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
    }
}
