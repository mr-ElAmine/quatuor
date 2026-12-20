use crate::domain::app_error::app_error_types::AppError;

/// CPU work on every core, for the rest of the program.
pub trait ParallelServiceInterface: Send + Sync {
    /// Runs one job per index, collecting the outputs in index order.
    fn map_indexed(&self, count: usize, work: &(dyn Fn(usize) -> Result<Vec<f32>, AppError> + Sync)) -> Result<Vec<Vec<f32>>, AppError>;
    /// Runs `work` on each job of `jobs` on the pool's threads. The first failure ends the pass and is returned.
    fn for_each_disjoint<'v>(
        &self,
        // The two output slices of each job, which no other job shares.
        jobs: Vec<(&'v mut [u32], &'v mut [u16])>,
        // Fills the two slices of the job of a number.
        work: &(dyn Fn(usize, &'v mut [u32], &'v mut [u16]) -> Result<(), AppError> + Sync),
        // Gets the jobs done and their total, on the calling thread, every 512 jobs and when the last job ends.
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(), AppError>;
}
