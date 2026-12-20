use std::sync::Arc;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::parallel_infrastructure_interface::ParallelInfrastructureInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;

/// CPU work on every core, over the parallel adapter.
pub struct ParallelService {
    adapter: Arc<dyn ParallelInfrastructureInterface>,
}

impl ParallelService {
    /// The jobs between two progress reports: V1 reported the repack every 512 matrices (`src/engine/weights.rs:171`).
    const PROGRESS_EVERY: usize = 512;

    pub fn new(adapter: Arc<dyn ParallelInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl ParallelServiceInterface for ParallelService {
    fn map_indexed(&self, count: usize, work: &(dyn Fn(usize) -> Result<Vec<f32>, AppError> + Sync)) -> Result<Vec<Vec<f32>>, AppError> {
        self.adapter.map_indexed(0..count, work)
    }

    fn for_each_disjoint<'v>(
        &self,
        jobs: Vec<(&'v mut [u32], &'v mut [u16])>,
        work: &(dyn Fn(usize, &'v mut [u32], &'v mut [u16]) -> Result<(), AppError> + Sync),
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(), AppError> {
        let total = jobs.len();
        self.adapter.for_each_disjoint(jobs, Self::PROGRESS_EVERY, work, &mut |done| progress(done, total))
    }
}
