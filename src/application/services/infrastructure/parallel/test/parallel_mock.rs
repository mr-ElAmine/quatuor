use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::parallel_infrastructure_interface::ParallelInfrastructureInterface;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;

/// The work of a job, as the parallel ports take it: `mock!` writes the type again without its parentheses.
type IndexedWork<'w> = dyn Fn(usize) -> Result<Vec<f32>, AppError> + Sync + 'w;
type ParallelWork<'v, 'w> = dyn Fn(usize, &'v mut [u32], &'v mut [u16]) -> Result<(), AppError> + Sync + 'w;

mock! {
    /// The thread pool, for the service's tests: `MockParallelInfrastructure`.
    pub ParallelInfrastructure {}

    impl ParallelInfrastructureInterface for ParallelInfrastructure {
        fn map_indexed<'w>(&self, indices: std::ops::Range<usize>, work: &'w IndexedWork<'w>) -> Result<Vec<Vec<f32>>, AppError>;
        fn for_each_disjoint<'v, 'w>(
            &self,
            jobs: Vec<(&'v mut [u32], &'v mut [u16])>,
            every: usize,
            work: &'w ParallelWork<'v, 'w>,
            progress: &mut dyn FnMut(usize),
        ) -> Result<(), AppError>;
    }
}

mock! {
    /// CPU work on every core, for its consumers' tests: `MockParallelService`.
    pub ParallelService {}

    impl ParallelServiceInterface for ParallelService {
        fn map_indexed<'w>(&self, count: usize, work: &'w IndexedWork<'w>) -> Result<Vec<Vec<f32>>, AppError>;
        fn for_each_disjoint<'v, 'w>(
            &self,
            jobs: Vec<(&'v mut [u32], &'v mut [u16])>,
            work: &'w ParallelWork<'v, 'w>,
            progress: &mut dyn FnMut(usize, usize),
        ) -> Result<(), AppError>;
    }
}
