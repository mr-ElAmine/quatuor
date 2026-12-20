use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread::Thread;

/// The end of a pass on the pool. Dropped when the pass returns, and also when a job's panic unwinds it: it marks the
/// pass finished and wakes the calling thread, so that the scope gives the panic back to the caller instead of leaving
/// the caller asleep.
pub struct RayonPassEnd<'a> {
    finished: &'a AtomicBool,
    caller: &'a Thread,
}

impl<'a> RayonPassEnd<'a> {
    pub fn new(finished: &'a AtomicBool, caller: &'a Thread) -> Self {
        Self { finished, caller }
    }
}

impl Drop for RayonPassEnd<'_> {
    fn drop(&mut self) {
        self.finished.store(true, Ordering::Release);
        self.caller.unpark();
    }
}
