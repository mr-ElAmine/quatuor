use crate::domain::app_error::app_error_types::AppError;

/// The thread pool of the CPU work: jobs over output slices that no two jobs share.
pub trait ParallelInfrastructureInterface: Send + Sync {
    /// Runs one job per index, collecting the outputs in index order.
    fn map_indexed(&self, indices: std::ops::Range<usize>, work: &(dyn Fn(usize) -> Result<Vec<f32>, AppError> + Sync)) -> Result<Vec<Vec<f32>>, AppError>;
    /// Runs `work` on each job of `jobs` on the pool's threads. The first failure ends the pass and is returned.
    fn for_each_disjoint<'v>(
        &self,
        // The two output slices of each job.
        jobs: Vec<(&'v mut [u32], &'v mut [u16])>,
        // The jobs done between two calls of `progress`.
        every: usize,
        // Fills the two slices of the job of a number.
        work: &(dyn Fn(usize, &'v mut [u32], &'v mut [u16]) -> Result<(), AppError> + Sync),
        // Gets the jobs done, on the calling thread, at each multiple of `every` and when the last job ends.
        progress: &mut dyn FnMut(usize),
    ) -> Result<(), AppError>;
}
