use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;

pub struct FixedClock;

impl ClockServiceInterface for FixedClock {
    fn now(&self) -> Instant {
        Instant::new(0.0)
    }

    fn seconds_since(&self, _: Instant) -> f64 {
        0.0
    }

    fn unix_nanos(&self) -> u128 {
        0
    }

    fn unix_seconds(&self) -> u64 {
        panic!("no wall time while decoding")
    }

    fn sleep(&self, _: f64) {
        panic!("no sleep while decoding")
    }
}
