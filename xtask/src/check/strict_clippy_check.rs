use std::collections::BTreeSet;

use cargo_metadata::Message;
use cargo_metadata::diagnostic::Diagnostic;
use cargo_metadata::diagnostic::DiagnosticLevel;
use serde::Deserialize;

use crate::check::check_constants::LEGACY_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::workspace_types::Workspace;

/// Clippy during the migration (§14): any diagnostic outside `src/legacy/` fails, and the legacy count may only fall.
pub struct StrictClippyCheck;

/// `xtask/strict-clippy-baseline.toml`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictClippyBaseline {
    legacy_diagnostics: usize,
}

/// The diagnostics of one clippy run, sorted by where they belong.
#[derive(Default)]
pub struct ClippyVerdict {
    legacy: BTreeSet<(String, String, usize, usize)>,
    refused: Vec<String>,
}

impl ClippyVerdict {
    /// Distinct legacy diagnostics, by lint, file, line and column.
    pub fn legacy_count(&self) -> usize {
        self.legacy.len()
    }

    pub fn refused_count(&self) -> usize {
        self.refused.len()
    }
}

impl StrictClippyCheck {
    const BASELINE_PATH: &str = "xtask/strict-clippy-baseline.toml";

    const COMMAND: [&str; 7] = ["clippy", "--workspace", "--all-targets", "--release", "--keep-going", "--message-format=json", "--quiet"];

    /// Summary lines carry no span: "aborting due to …", "… warnings emitted".
    fn is_summary(diagnostic: &Diagnostic) -> bool {
        diagnostic.spans.is_empty() && (diagnostic.message.starts_with("aborting due to") || diagnostic.message.contains("emitted"))
    }

    pub fn sort(verdict: &mut ClippyVerdict, diagnostic: &Diagnostic) {
        if !(diagnostic.level == DiagnosticLevel::Error || diagnostic.level == DiagnosticLevel::Warning || diagnostic.level == DiagnosticLevel::Ice)
            || Self::is_summary(diagnostic)
        {
            return;
        }
        let code = diagnostic.code.as_ref().map_or_default(|code| code.code.clone());
        let primary = diagnostic.spans.iter().find(|span| span.is_primary);
        if let Some(span) = primary
            && code.starts_with("clippy::")
            && span.file_name.starts_with(LEGACY_DIRECTORY)
        {
            verdict.legacy.insert((code, span.file_name.clone(), span.line_start, span.column_start));
            return;
        }
        verdict.refused.push(diagnostic.to_string());
    }
}

impl CheckInterface for StrictClippyCheck {
    fn name(&self) -> &'static str {
        "clippy (strict_clippy)"
    }

    fn run(&self, workspace: &Workspace) -> Result<Vec<String>, CheckError> {
        let baseline: StrictClippyBaseline = workspace.toml(Self::BASELINE_PATH)?;
        let output = workspace.run("cargo", &Self::COMMAND)?;
        let mut verdict = ClippyVerdict::default();
        let mut finished = false;
        for message in Message::parse_stream(output.stdout().as_bytes()) {
            match message.or_fail(|| String::from("cannot read clippy's JSON output"))? {
                Message::CompilerMessage(compiler) => Self::sort(&mut verdict, &compiler.message),
                Message::BuildFinished(build) => finished = build.success,
                Message::CompilerArtifact(_) | Message::BuildScriptExecuted(_) | Message::TextLine(_) => {}
                other => verdict.refused.push(format!("unexpected cargo message: {other:?}")),
            }
        }
        if verdict.refused_count() > 0 {
            return Err(CheckError::new(format!(
                "{}\nfix: fix the code; no suppression. A lint wrong for the whole project changes level in Cargo.toml.",
                verdict.refused.join("\n")
            )));
        }
        if !finished && verdict.legacy.is_empty() {
            return Err(CheckError::new(format!("clippy failed without a diagnostic:\n{}", output.printed())));
        }
        let count = verdict.legacy_count();
        if count > baseline.legacy_diagnostics {
            return Err(CheckError::new(format!(
                "src/legacy/ has {count} clippy diagnostics, more than the baseline {}.\nfix: moved or edited legacy code must not add diagnostics.",
                baseline.legacy_diagnostics
            )));
        }
        let mut notes = vec![format!("{count} clippy diagnostics left in src/legacy/ (baseline {})", baseline.legacy_diagnostics)];
        if count < baseline.legacy_diagnostics {
            notes.push(format!("lower legacy_diagnostics to {count} in {}", Self::BASELINE_PATH));
        }
        Ok(notes)
    }
}
