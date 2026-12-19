use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::clock::clock_service::ClockService;
use crate::application::services::infrastructure::clock::test::clock_mock::MockClockInfrastructure;
use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;

#[test]
fn unix_seconds_reads_the_adapter_once() {
    let mut adapter = MockClockInfrastructure::new();
    adapter.expect_unix_seconds().times(1).return_const(1_766_102_400_u64);
    assert_eq!(ClockService::new(Arc::new(adapter)).unix_seconds(), 1_766_102_400);
}

#[test]
fn now_reads_the_adapter_once() {
    let mut adapter = MockClockInfrastructure::new();
    adapter.expect_now().times(1).return_const(Instant::new(3.0));
    assert_eq!(ClockService::new(Arc::new(adapter)).now(), Instant::new(3.0));
}

#[test]
fn seconds_since_reads_the_adapter_once_and_subtracts() {
    let mut adapter = MockClockInfrastructure::new();
    adapter.expect_now().times(1).return_const(Instant::new(3.5));
    assert_eq!(ClockService::new(Arc::new(adapter)).seconds_since(Instant::new(1.0)), 2.5);
}

#[test]
fn sleep_hands_its_seconds_to_the_adapter() {
    let mut adapter = MockClockInfrastructure::new();
    adapter.expect_sleep().with(eq(0.05)).times(1).return_const(());
    ClockService::new(Arc::new(adapter)).sleep(0.05);
}
