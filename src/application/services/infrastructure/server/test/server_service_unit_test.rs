use std::sync::Arc;

use crate::application::services::infrastructure::server::server_service::ServerService;
use crate::application::services::infrastructure::server::test::server_mock::FailingServerMock;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::server_service_interface::ServerServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn a_bind_failure_reaches_the_caller_before_warm_server_output() {
    let server = ServerService::new(Arc::new(FailingServerMock));
    let mut ready = false;
    let mut ran = false;
    let result = server.serve(
        0,
        Box::new(|| {
            ready = true;
            Ok(())
        }),
        &|_| {},
        Box::new(|| {
            ran = true;
            Ok(())
        }),
    );
    assert_eq!(result, Err(AppError::new(TEST_FAILED, "bind failed")));
    assert!(!ready && !ran);
}
