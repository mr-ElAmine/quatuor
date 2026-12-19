use std::path::Path;
use std::path::PathBuf;

use ignore::overrides::OverrideBuilder;
use serde::Deserialize;

use crate::check::check_constants::SOURCE_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// The `files` and `ignores` globs of every ast-grep rule are well formed and inside `src/` (§12.5).
/// During the migration a glob that matches no file yet is listed and does not fail.
pub struct RuleScopeCheck;

/// The part of `sgconfig.yml` the check reads.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SgConfig {
    rule_dirs: Vec<String>,
}

/// The part of an ast-grep rule the check reads.
#[derive(Deserialize)]
struct AstGrepRule {
    id: String,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    ignores: Vec<String>,
}

impl RuleScopeCheck {
    const CONFIG: &str = "sgconfig.yml";

    /// A glob anchored in `src/`, or one that matches at any depth.
    const ANCHORS: [&str; 2] = ["src/", "**/"];

    /// Whether the glob matches one of the files; an error when it is malformed.
    fn matches_any(workspace: &Workspace, glob: &str, files: &[&PathBuf]) -> Result<bool, CheckError> {
        let mut builder = OverrideBuilder::new(workspace.path(""));
        builder.add(glob).or_fail(|| String::from("malformed"))?;
        let globs = builder.build().or_fail(|| String::from("malformed"))?;
        Ok(files.iter().any(|file| globs.matched(file, false).is_whitelist()))
    }

    fn is_rule_file(path: &Path, folders: &[String]) -> bool {
        folders.iter().any(|folder| path.starts_with(folder)) && path.extension().is_some_and(|ext| ext == "yml" || ext == "yaml")
    }
}

impl CheckInterface for RuleScopeCheck {
    fn name(&self) -> &'static str {
        "rule-scopes"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let config: SgConfig = serde_saphyr::from_str(&workspace.read(Self::CONFIG)?).or_fail(|| format!("{} is invalid", Self::CONFIG))?;
        let files = workspace.files()?;
        let sources: Vec<&PathBuf> = files.iter().filter(|path| path.starts_with(SOURCE_DIRECTORY)).collect();
        let mut findings = Vec::new();
        let mut notes = Vec::new();
        for rule_file in files.iter().filter(|path| Self::is_rule_file(path, &config.rule_dirs)) {
            let rules: Vec<AstGrepRule> = serde_saphyr::from_multiple(&workspace.read(rule_file)?).or_fail(|| format!("{} is invalid", rule_file.display()))?;
            for rule in &rules {
                for glob in rule.files.iter().chain(&rule.ignores) {
                    if !Self::ANCHORS.iter().any(|anchor| glob.starts_with(anchor)) {
                        findings.push(format!("{}: rule {}: `{glob}` is outside src/", rule_file.display(), rule.id));
                        continue;
                    }
                    match Self::matches_any(workspace, glob, &sources) {
                        Ok(true) => {}
                        Ok(false) => notes.push(format!("rule {}: `{glob}` matches no file yet", rule.id)),
                        Err(error) => findings.push(format!("{}: rule {}: `{glob}`: {error}", rule_file.display(), rule.id)),
                    }
                }
            }
        }
        if findings.is_empty() {
            return Ok(notes);
        }
        Err(CheckError::new(format!("{}\nfix: scope each rule with globs under src/ (or **/ for test folders).", findings.join("\n"))))
    }
}
