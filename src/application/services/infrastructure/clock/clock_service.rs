use std::sync::Arc;

use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::infrastructure::clock_infrastructure_interface::ClockInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;

/// Time for the rest of the program, over the clock adapter.
pub struct ClockService {
    adapter: Arc<dyn ClockInfrastructureInterface>,
}

impl ClockService {
    pub fn new(adapter: Arc<dyn ClockInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl ClockServiceInterface for ClockService {
    fn unix_nanos(&self) -> u128 {
        self.adapter.unix_nanos()
    }

    fn unix_seconds(&self) -> u64 {
        self.adapter.unix_seconds()
    }

    fn now(&self) -> Instant {
        self.adapter.now()
    }

    fn seconds_since(&self, start: Instant) -> f64 {
        self.adapter.now().seconds_since(start)
    }

    fn sleep(&self, seconds: f64) {
        self.adapter.sleep(seconds);
    }
}
