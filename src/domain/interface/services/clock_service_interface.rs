use crate::domain::clock::clock_types::Instant;

/// Time for the rest of the program.
pub trait ClockServiceInterface: Send + Sync {
    /// Seconds since the Unix epoch; 0 before it.
    fn unix_nanos(&self) -> u128;
    fn unix_seconds(&self) -> u64;

    /// A reading of the monotonic clock.
    fn now(&self) -> Instant;

    /// The seconds from `start` to now.
    fn seconds_since(&self, start: Instant) -> f64;

    /// Blocks the calling thread for `seconds`.
    fn sleep(&self, seconds: f64);
}
