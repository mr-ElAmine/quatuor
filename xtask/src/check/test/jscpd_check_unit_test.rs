use crate::check::jscpd_check::JscpdClone;
use crate::check::jscpd_check::JscpdReport;

const REPORT: &str = r#"{"duplicates": [
  {"firstFile": {"name": "src/legacy/cli/run.rs", "start": 1, "end": 9}, "secondFile": {"name": "src/legacy/cli/bench.rs", "start": 3, "end": 11}},
  {"firstFile": {"name": "src/legacy/cli/run.rs", "start": 1, "end": 9}, "secondFile": {"name": "src/domain/run_types.rs", "start": 3, "end": 11}}
], "statistics": {}}"#;

#[test]
fn only_a_clone_with_both_sides_in_legacy_is_tolerated() {
    let report: JscpdReport = serde_json::from_str(REPORT).expect("the report parses");
    let tolerated: Vec<bool> = report.duplicates().iter().map(JscpdClone::in_legacy).collect();
    assert_eq!(tolerated, [true, false]);
}
