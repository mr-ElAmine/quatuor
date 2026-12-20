use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::server_infrastructure_interface::ServerInfrastructureInterface;

use crate::infrastructure::server::tiny_http::tiny_http_infrastructure::TinyHttpInfrastructure;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn a_fatal_work_failure_unblocks_a_real_listener() {
    let mut ready = false;
    let result = TinyHttpInfrastructure.serve(
        0,
        Box::new(|| {
            ready = true;
            Ok(())
        }),
        &|_| {},
        Box::new(|| Err(AppError::new(TEST_FAILED, "fatal cycle"))),
    );
    assert!(ready);
    assert_eq!(result, Err(AppError::new(TEST_FAILED, "fatal cycle")));
}
