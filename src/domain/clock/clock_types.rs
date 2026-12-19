/// A reading of the monotonic clock: seconds since the clock adapter started.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instant(f64);

impl Instant {
    pub fn new(seconds: f64) -> Self {
        Self(seconds)
    }

    /// The seconds from `earlier` to this reading.
    pub fn seconds_since(self, earlier: Instant) -> f64 {
        self.0 - earlier.0
    }
}
