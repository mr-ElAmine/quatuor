use std::fs;

/// The kernel names of a list of `tests/metal/`: the functions of one Metal library, sorted, one per line.
pub fn listed(file: &str) -> Vec<String> {
    let text = fs::read_to_string(format!("{}/tests/metal/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    text.lines().map(str::to_owned).collect()
}

/// The names `Display` writes, sorted, after checking that no two kernels share one.
pub fn sorted_distinct(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    let count = names.len();
    names.dedup();
    assert_eq!(names.len(), count, "two kernels write the same name");
    names
}
