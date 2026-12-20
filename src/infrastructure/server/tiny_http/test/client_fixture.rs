use std::thread;

/// Runs a sequence of requests concurrently with the scheduler, just as a client of the HTTP adapter does.
pub fn with_client<T>(requests: impl FnOnce() + Send, serve: impl FnOnce() -> T) -> T {
    thread::scope(|scope| {
        scope.spawn(requests);
        serve()
    })
}
