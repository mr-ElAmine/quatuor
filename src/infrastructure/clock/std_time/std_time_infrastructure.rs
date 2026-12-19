use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use crate::domain::interface::infrastructure::clock_infrastructure_interface::ClockInfrastructureInterface;

/// The clocks of `std::time`.
pub struct StdTimeInfrastructure;

impl ClockInfrastructureInterface for StdTimeInfrastructure {
    fn unix_seconds(&self) -> u64 {
        // A clock set before the epoch reads 0, as V1's `unix_time` (src/serve/api.rs:236-238).
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_secs())
    }
}
