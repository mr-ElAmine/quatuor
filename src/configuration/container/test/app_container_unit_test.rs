use std::collections::BTreeSet;
use std::process::ExitCode;

use mockall::predicate::eq;

use crate::application::services::infrastructure::console::test::console_mock::MockConsoleService;
use crate::configuration::app_error_code::LAYERS;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::test::error_code_fixture::TEST_FAILED;

/// The crate name that starts every `module_path!()`.
const CRATE: &str = "quatuor::";

/// The suffix of every file that declares codes.
const OWNER_FILE: &str = "_error_code";

fn codes() -> Vec<ErrorCode> {
    LAYERS.iter().flat_map(|layer| layer.iter()).flat_map(|owner| owner.iter()).copied().collect()
}

#[test]
fn every_code_name_is_unique() {
    let mut seen = BTreeSet::new();
    for code in codes() {
        assert!(seen.insert(code.name), "{} is declared twice", code.name);
    }
}

#[test]
fn every_code_is_owned_by_an_error_code_module() {
    for code in codes() {
        assert!(code.owner.starts_with(CRATE) && code.owner.ends_with(OWNER_FILE), "{} is owned by {}", code.name, code.owner);
    }
}

#[test]
fn every_code_starts_with_its_owner_subject() {
    for code in codes() {
        let file = code.owner.rsplit("::").next().unwrap();
        let subject = file.strip_suffix(OWNER_FILE).unwrap().to_uppercase();
        assert!(code.name.starts_with(&format!("{subject}_")), "{} does not start with {subject}_", code.name);
    }
}

#[test]
fn a_success_exits_with_0_and_prints_nothing() {
    // No expectation: any console call fails the test.
    let console = MockConsoleService::new();
    assert_eq!(AppContainer::exit_code(&console, Ok(())), ExitCode::SUCCESS);
}

#[test]
fn a_failure_prints_its_block_report_and_exits_with_1() {
    let mut console = MockConsoleService::new();
    console.expect_err_line().with(eq("Error: --slots runs from 1 to 16")).times(1).returning(|_| Ok(()));
    assert_eq!(AppContainer::exit_code(&console, Err(AppError::new(TEST_FAILED, "--slots runs from 1 to 16"))), ExitCode::FAILURE);
}

#[test]
fn a_failure_exits_with_1_even_when_stderr_fails() {
    let mut console = MockConsoleService::new();
    console.expect_err_line().with(eq("Error: --slots runs from 1 to 16")).times(1).returning(|_| Err(AppError::new(TEST_FAILED, "cannot write to stderr")));
    assert_eq!(AppContainer::exit_code(&console, Err(AppError::new(TEST_FAILED, "--slots runs from 1 to 16"))), ExitCode::FAILURE);
}
