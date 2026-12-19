use std::path::Path;
use std::path::PathBuf;

use crate::check::links_check::LinksCheck;

#[test]
fn a_relative_link_resolves_from_its_page_without_its_anchor() {
    let target = LinksCheck::target(Path::new("docs/standards/api.md"), "../experiences.md#e43");
    assert_eq!(target, Some(PathBuf::from("docs/standards/../experiences.md")));
}

#[test]
fn a_link_from_the_root_resolves_from_the_root() {
    assert_eq!(LinksCheck::target(Path::new("docs/standards/api.md"), "/README.md"), Some(PathBuf::from("README.md")));
}

#[test]
fn web_addresses_and_anchors_are_not_files() {
    assert_eq!(LinksCheck::target(Path::new("README.md"), "https://example.org/a.md"), None);
    assert_eq!(LinksCheck::target(Path::new("README.md"), "#usage"), None);
}
