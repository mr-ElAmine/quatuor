use mockall::mock;

use crate::domain::interface::infrastructure::clock_infrastructure_interface::ClockInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;

mock! {
    /// The clock library, for the service's tests: `MockClockInfrastructure`.
    pub ClockInfrastructure {}

    impl ClockInfrastructureInterface for ClockInfrastructure {
        fn unix_seconds(&self) -> u64;
    }
}

mock! {
    /// The clock, for its consumers' tests: `MockClockService`.
    pub ClockService {}

    impl ClockServiceInterface for ClockService {
        fn unix_seconds(&self) -> u64;
    }
}
