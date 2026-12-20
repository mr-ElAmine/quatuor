use crate::application::services::infrastructure::parallel::test::parallel_mock::MockParallelService;

/// A parallel service that runs the jobs in order on the calling thread, then reports them all done.
pub fn in_order() -> MockParallelService {
    passes_in_order(1)
}

pub fn passes_in_order(count: usize) -> MockParallelService {
    let mut parallel = MockParallelService::new();
    parallel.expect_for_each_disjoint().times(count).returning(|jobs, work, progress| {
        let total = jobs.len();
        for (number, (codes, scales)) in jobs.into_iter().enumerate() {
            work(number, codes, scales)?;
        }
        progress(total, total);
        Ok(())
    });
    parallel
}
