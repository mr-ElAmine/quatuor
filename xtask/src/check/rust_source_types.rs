use std::path::Path;
use std::path::PathBuf;

use crate::check::check_constants::LEGACY_DIRECTORY;
use crate::check::check_constants::SOURCE_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;

/// One parsed Rust file of `src/`.
pub struct RustSource {
    path: PathBuf,
    file: syn::File,
}

impl RustSource {
    /// Every Rust file of `src/`, `src/legacy/` included, parsed.
    pub fn load_all(workspace: &Workspace) -> Result<Vec<Self>, CheckError> {
        let mut sources = Vec::new();
        for path in workspace.files_in(SOURCE_DIRECTORY, "rs")? {
            let text = workspace.read(&path)?;
            sources.push(Self::parse(path, &text)?);
        }
        Ok(sources)
    }

    pub fn parse(path: PathBuf, text: &str) -> Result<Self, CheckError> {
        let file = syn::parse_file(text).or_fail(|| format!("cannot parse {}", path.display()))?;
        Ok(Self { path, file })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file(&self) -> &syn::File {
        &self.file
    }

    pub fn is_legacy(&self) -> bool {
        self.path.starts_with(LEGACY_DIRECTORY)
    }

    /// The file name without `.rs`.
    pub fn stem(&self) -> String {
        self.path.file_stem().map_or_default(|stem| stem.to_string_lossy().into_owned())
    }

    /// The folder the file sits in.
    pub fn folder(&self) -> &Path {
        self.path.parent().unwrap_or_else(|| Path::new(""))
    }
}
