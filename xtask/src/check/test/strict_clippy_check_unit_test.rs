use cargo_metadata::diagnostic::Diagnostic;

use crate::check::strict_clippy_check::ClippyVerdict;
use crate::check::strict_clippy_check::StrictClippyCheck;

fn diagnostic(code: &str, file: &str) -> Diagnostic {
    let span = format!(
        r#"{{"file_name": "{file}", "byte_start": 0, "byte_end": 1, "line_start": 3, "line_end": 3, "column_start": 5, "column_end": 6,
        "is_primary": true, "text": [], "label": null, "suggested_replacement": null, "suggestion_applicability": null, "expansion": null}}"#
    );
    let json = format!(
        r#"{{"message": "m", "code": {{"code": "{code}", "explanation": null}}, "level": "error", "spans": [{span}], "children": [], "rendered": "r"}}"#
    );
    serde_json::from_str(&json).expect("the diagnostic parses")
}

fn sorted(diagnostics: &[Diagnostic]) -> ClippyVerdict {
    let mut verdict = ClippyVerdict::default();
    for diagnostic in diagnostics {
        StrictClippyCheck::sort(&mut verdict, diagnostic);
    }
    verdict
}

#[test]
fn a_legacy_clippy_diagnostic_is_counted_once_per_place() {
    let legacy = diagnostic("clippy::unreadable_literal", "src/legacy/formats/quant_tables.rs");
    let verdict = sorted(&[legacy.clone(), legacy]);
    assert_eq!((verdict.legacy_count(), verdict.refused_count()), (1, 0));
}

#[test]
fn a_clippy_diagnostic_outside_legacy_is_refused() {
    let verdict = sorted(&[diagnostic("clippy::unwrap_used", "src/main.rs")]);
    assert_eq!((verdict.legacy_count(), verdict.refused_count()), (0, 1));
}

#[test]
fn a_rustc_diagnostic_is_refused_even_in_legacy() {
    let verdict = sorted(&[diagnostic("unused_qualifications", "src/legacy/gpu/mod.rs")]);
    assert_eq!((verdict.legacy_count(), verdict.refused_count()), (0, 1));
}

#[test]
fn the_summary_line_is_not_a_diagnostic() {
    let summary = serde_json::from_str(
        r#"{"message": "aborting due to 2 previous errors", "code": null, "level": "error", "spans": [], "children": [], "rendered": "r"}"#,
    )
    .expect("the summary parses");
    let verdict = sorted(&[summary]);
    assert_eq!((verdict.legacy_count(), verdict.refused_count()), (0, 0));
}
