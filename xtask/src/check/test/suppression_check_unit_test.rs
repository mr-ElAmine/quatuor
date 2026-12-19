use std::path::Path;

use crate::check::suppression_check::SuppressionCheck;
use crate::check::suppression_check::SuppressionMarkers;
use crate::check::workspace_types::Workspace;

fn findings(text: &str) -> Vec<String> {
    let workspace = Workspace::locate().expect("the workspace is found");
    let markers: SuppressionMarkers = workspace.toml(SuppressionMarkers::PATH).expect("the markers file loads");
    SuppressionCheck::findings(&markers, Path::new("src/main.rs"), text)
}

// The fixtures build each marker at run time, so this file carries none.

#[test]
fn a_lint_level_attribute_is_refused_with_its_line() {
    let found = findings(&format!("fn a() {{}}\n#[{}(dead_code)]\nfn b() {{}}\n", "allow"));
    assert_eq!(found, [format!("src/main.rs:2: #[{}", "allow")]);
}

#[test]
fn a_level_set_through_cfg_attr_is_refused() {
    let found = findings(&format!("#[cfg_attr(test, {}(dead_code))]\nfn a() {{}}\n", "allow"));
    assert_eq!(found.len(), 1, "{found:?}");
}

#[test]
fn clean_code_passes() {
    assert_eq!(findings("#[cfg_attr(test, mockall::automock)]\npub trait Clock {}\n"), Vec::<String>::new());
}
