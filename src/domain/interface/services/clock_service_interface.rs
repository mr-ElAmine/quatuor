/// Time for the rest of the program.
pub trait ClockServiceInterface: Send + Sync {
    /// Seconds since the Unix epoch; 0 before it.
    fn unix_seconds(&self) -> u64;
}
