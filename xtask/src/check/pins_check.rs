use cargo_metadata::Dependency;
use cargo_metadata::MetadataCommand;
use cargo_metadata::semver::Op;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// Every dependency of every package is pinned `=x.y.z`, from crates.io, with no `[patch]` (§12.5).
pub struct PinsCheck;

impl PinsCheck {
    /// The one path dependency allowed: the xtask crate itself.
    const PATH_DEPENDENCY: &str = "xtask";

    fn problem(dependency: &Dependency) -> Option<String> {
        if dependency.path.is_some() {
            return (dependency.name != Self::PATH_DEPENDENCY).then(|| String::from("a path dependency"));
        }
        if dependency.source.as_ref().is_some_and(|source| !source.is_crates_io()) {
            return Some(String::from("a source other than crates.io"));
        }
        let exact = match dependency.req.comparators.as_slice() {
            [only] => only.op == Op::Exact && only.minor.is_some() && only.patch.is_some() && only.pre.is_empty(),
            [] | [_, _, ..] => false,
        };
        (!exact).then(|| format!("version \"{}\", not =x.y.z", dependency.req))
    }
}

impl CheckInterface for PinsCheck {
    fn name(&self) -> &'static str {
        "pins"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let mut findings = Vec::new();
        let manifest: toml::Table = workspace.toml("Cargo.toml")?;
        if manifest.contains_key("patch") {
            findings.push(String::from("Cargo.toml: a [patch] section"));
        }
        let metadata = MetadataCommand::new()
            .manifest_path(workspace.path("Cargo.toml"))
            .no_deps()
            .exec()
            .or_fail(|| String::from("cannot read the workspace metadata"))?;
        for package in metadata.workspace_packages() {
            for dependency in &package.dependencies {
                if let Some(problem) = Self::problem(dependency) {
                    findings.push(format!("{}: {} ({:?}): {problem}", package.name, dependency.name, dependency.kind));
                }
            }
        }
        if findings.is_empty() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!("{}\nfix: pin every dependency as \"=x.y.z\" from crates.io.", findings.join("\n"))))
    }
}
