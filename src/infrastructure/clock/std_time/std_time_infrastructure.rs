use std::thread;
use std::time::Duration;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::infrastructure::clock_infrastructure_interface::ClockInfrastructureInterface;

/// The clocks of `std::time`; monotonic readings count from the adapter's creation.
pub struct StdTimeInfrastructure {
    start: std::time::Instant,
}

impl Default for StdTimeInfrastructure {
    fn default() -> Self {
        Self { start: std::time::Instant::now() }
    }
}

impl ClockInfrastructureInterface for StdTimeInfrastructure {
    fn unix_nanos(&self) -> u128 {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_nanos())
    }

    fn unix_seconds(&self) -> u64 {
        // A clock set before the epoch reads 0, as V1's `unix_time` (src/serve/api.rs:236-238).
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_secs())
    }

    fn now(&self) -> Instant {
        Instant::new(self.start.elapsed().as_secs_f64())
    }

    fn sleep(&self, seconds: f64) {
        thread::sleep(Duration::from_secs_f64(seconds));
    }
}
