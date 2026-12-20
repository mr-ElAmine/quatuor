use crate::domain::clock::clock_types::Instant;

/// The clock library: wall time, monotonic time and sleep.
pub trait ClockInfrastructureInterface: Send + Sync {
    /// Seconds since the Unix epoch; 0 before it.
    fn unix_nanos(&self) -> u128;
    fn unix_seconds(&self) -> u64;

    /// A reading of the monotonic clock.
    fn now(&self) -> Instant;

    /// Blocks the calling thread for `seconds`.
    fn sleep(&self, seconds: f64);
}
