use std::fs;

/// The text of `tests/recordings/v1/<file>`.
pub fn recording(file: &str) -> String {
    fs::read_to_string(format!("{}/tests/recordings/v1/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}
