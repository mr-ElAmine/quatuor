use mockall::mock;

use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::infrastructure::clock_infrastructure_interface::ClockInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;

mock! {
    /// The clock library, for the service's tests: `MockClockInfrastructure`.
    pub ClockInfrastructure {}

    impl ClockInfrastructureInterface for ClockInfrastructure {
        fn unix_nanos(&self) -> u128;
        fn unix_seconds(&self) -> u64;
        fn now(&self) -> Instant;
        fn sleep(&self, seconds: f64);
    }
}

mock! {
    /// The clock, for its consumers' tests: `MockClockService`.
    pub ClockService {}

    impl ClockServiceInterface for ClockService {
        fn unix_nanos(&self) -> u128;
        fn unix_seconds(&self) -> u64;
        fn now(&self) -> Instant;
        fn seconds_since(&self, start: Instant) -> f64;
        fn sleep(&self, seconds: f64);
    }
}
