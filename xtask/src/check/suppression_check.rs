use std::path::Path;

use serde::Deserialize;

use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// No file carries a marker that silences a tool (§12.3).
pub struct SuppressionCheck;

/// `xtask/suppression-markers.toml`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuppressionMarkers {
    markers: Vec<String>,
    cfg_attr_levels: Vec<String>,
}

impl SuppressionMarkers {
    pub const PATH: &str = "xtask/suppression-markers.toml";
}

impl SuppressionCheck {
    /// The markers file lists the markers; the docs describe them without writing them.
    fn scanned(path: &Path) -> bool {
        path != Path::new(SuppressionMarkers::PATH)
    }

    pub fn findings(markers: &SuppressionMarkers, path: &Path, text: &str) -> Vec<String> {
        let mut findings = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let place = format!("{}:{}", path.display(), index + 1);
            for marker in markers.markers.iter().filter(|marker| line.contains(marker.as_str())) {
                findings.push(format!("{place}: {marker}"));
            }
            if let Some((_, rest)) = line.split_once("cfg_attr(")
                && let Some(level) = markers.cfg_attr_levels.iter().find(|level| rest.contains(level.as_str()))
            {
                findings.push(format!("{place}: cfg_attr(…, {level}"));
            }
        }
        findings
    }
}

impl CheckInterface for SuppressionCheck {
    fn name(&self) -> &'static str {
        "suppression"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let markers: SuppressionMarkers = workspace.toml(SuppressionMarkers::PATH)?;
        let mut findings = Vec::new();
        for path in workspace.files()?.iter().filter(|path| Self::scanned(path)) {
            if let Some(text) = workspace.text(path)? {
                findings.extend(Self::findings(&markers, path, &text));
            }
        }
        if findings.is_empty() {
            return Ok(Vec::new());
        }
        Err(CheckError::new(format!(
            "{}\nfix: remove the marker. A lint that is wrong for the whole project changes level in Cargo.toml, with its reason in docs/standards/regles.md.",
            findings.join("\n")
        )))
    }
}
