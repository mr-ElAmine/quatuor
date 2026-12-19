use std::sync::Arc;

use crate::application::services::infrastructure::clock::clock_service::ClockService;
use crate::application::services::infrastructure::clock::test::clock_mock::MockClockInfrastructure;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;

#[test]
fn unix_seconds_reads_the_adapter_once() {
    let mut adapter = MockClockInfrastructure::new();
    adapter.expect_unix_seconds().times(1).return_const(1_766_102_400_u64);
    assert_eq!(ClockService::new(Arc::new(adapter)).unix_seconds(), 1_766_102_400);
}
