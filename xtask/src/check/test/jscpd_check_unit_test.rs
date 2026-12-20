use crate::check::jscpd_check::JscpdClone;
use crate::check::jscpd_check::JscpdReport;

const REPORT: &str = r#"{"duplicates": [
  {"firstFile": {"name": "src/entrypoints/cli/run.rs", "start": 1, "end": 9}, "secondFile": {"name": "src/entrypoints/cli/bench.rs", "start": 3, "end": 11}},
  {"firstFile": {"name": "src/entrypoints/cli/run.rs", "start": 1, "end": 9}, "secondFile": {"name": "src/domain/run_types.rs", "start": 3, "end": 11}}
], "statistics": {}}"#;

#[test]
fn every_clone_identifies_both_ranges() {
    let report: JscpdReport = serde_json::from_str(REPORT).expect("the report parses");
    let pairs: Vec<_> = report.duplicates().iter().map(JscpdClone::describe).collect();
    assert_eq!(
        pairs,
        ["src/entrypoints/cli/run.rs:1-9 and src/entrypoints/cli/bench.rs:3-11", "src/entrypoints/cli/run.rs:1-9 and src/domain/run_types.rs:3-11"]
    );
}
