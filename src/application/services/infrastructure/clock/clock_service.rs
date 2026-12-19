use std::sync::Arc;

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
    fn unix_seconds(&self) -> u64 {
        self.adapter.unix_seconds()
    }
}
