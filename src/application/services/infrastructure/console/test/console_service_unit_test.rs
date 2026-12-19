use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::console::console_service::ConsoleService;
use crate::application::services::infrastructure::console::test::console_mock::MockConsoleInfrastructure;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn err_line_writes_the_text_and_one_newline_to_stderr() {
    let mut adapter = MockConsoleInfrastructure::new();
    adapter.expect_write_err().with(eq("Error: cannot list missing-model\n")).times(1).returning(|_| Ok(()));
    assert_eq!(ConsoleService::new(Arc::new(adapter)).err_line("Error: cannot list missing-model"), Ok(()));
}

#[test]
fn err_line_returns_the_adapter_failure() {
    let mut adapter = MockConsoleInfrastructure::new();
    adapter.expect_write_err().with(eq("text\n")).times(1).returning(|_| Err(AppError::new(TEST_FAILED, "cannot write to stderr")));
    assert_eq!(ConsoleService::new(Arc::new(adapter)).err_line("text"), Err(AppError::new(TEST_FAILED, "cannot write to stderr")));
}
