use std::path::PathBuf;

use crate::check::ports_check::PortsCheck;
use crate::check::rust_source_types::RustSource;

fn findings(files: &[(&str, &str)]) -> Vec<String> {
    let sources: Vec<RustSource> = files.iter().map(|(path, text)| RustSource::parse(PathBuf::from(path), text).expect("the fixture parses")).collect();
    PortsCheck::findings(&sources)
}

const PORT: (&str, &str) = ("src/domain/interface/clock_service_interface.rs", "pub trait ClockServiceInterface { fn now(&self) -> u64; }");

const REAL: (&str, &str) = ("src/application/services/clock/clock_service.rs", "impl ClockServiceInterface for ClockService { fn now(&self) -> u64 { 0 } }");

#[test]
fn a_port_with_one_implementation_is_refused() {
    let found = findings(&[PORT, REAL]);
    assert!(found[0].contains("`ClockServiceInterface` has 1 implementation(s)"), "{found:?}");
}

#[test]
fn a_mock_counts_as_an_implementation() {
    let mock = (
        "src/application/services/clock/test/clock_mock.rs",
        "mockall::mock! { pub Clock {} impl crate::domain::interface::ClockServiceInterface for Clock { fn now(&self) -> u64; } }",
    );
    assert_eq!(findings(&[PORT, REAL, mock]), Vec::<String>::new());
}

#[test]
fn an_automock_attribute_counts_as_an_implementation() {
    let port = ("src/domain/interface/clock_service_interface.rs", "#[cfg_attr(test, mockall::automock)]\npub trait ClockServiceInterface {}");
    assert_eq!(findings(&[port, REAL]), Vec::<String>::new());
}
