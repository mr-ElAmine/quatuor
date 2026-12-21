use std::fs;

use crate::parity::summary_command::Scenario;

#[test]
fn the_recorder_rejects_truncation_noncanonical_json_and_inconsistent_buffers() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("trace.jsonl");
    let line = "{\"buffers\":[[0,8,0,0]],\"event\":\"dispatch\",\"kernel\":\"a\"}\n";
    let check = |data: &str| {
        fs::write(&path, data).unwrap();
        Scenario::read(&path, String::new(), true, None)
    };
    assert!(check(line).is_ok());
    assert!(check(line.trim_end()).is_err());
    assert!(check(&format!(" {line}")).is_err());
    assert!(check(&line.replace("0,0]", "0,1]")).is_err());
    assert!(check(&format!("{line}{}", line.replace(",8,", ",9,"))).is_err());
}
