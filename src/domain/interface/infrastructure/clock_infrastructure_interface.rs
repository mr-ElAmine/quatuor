/// The clock library: wall time.
pub trait ClockInfrastructureInterface: Send + Sync {
    /// Seconds since the Unix epoch; 0 before it.
    fn unix_seconds(&self) -> u64;
}
