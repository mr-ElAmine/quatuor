use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;

use rayon::iter::IndexedParallelIterator;
use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelIterator;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::parallel_infrastructure_interface::ParallelInfrastructureInterface;
use crate::infrastructure::parallel::rayon::rayon_pass_types::RayonPassEnd;

/// rayon's global pool, at its default size: one thread per logical CPU, as V1's `available_parallelism`.
pub struct RayonInfrastructure;

impl ParallelInfrastructureInterface for RayonInfrastructure {
    fn map_indexed(&self, indices: std::ops::Range<usize>, work: &(dyn Fn(usize) -> Result<Vec<f32>, AppError> + Sync)) -> Result<Vec<Vec<f32>>, AppError> {
        indices.into_par_iter().map(work).collect()
    }

    fn for_each_disjoint<'v>(
        &self,
        jobs: Vec<(&'v mut [u32], &'v mut [u16])>,
        every: usize,
        work: &(dyn Fn(usize, &'v mut [u32], &'v mut [u16]) -> Result<(), AppError> + Sync),
        progress: &mut dyn FnMut(usize),
    ) -> Result<(), AppError> {
        let total = jobs.len();
        let done = AtomicUsize::new(0);
        let finished = AtomicBool::new(false);
        let caller = thread::current();
        let mut outcome = Ok(());
        rayon::in_place_scope(|scope| {
            // The pass runs on the pool; the calling thread sleeps until a count to report, or the end, wakes it.
            scope.spawn(|_| {
                // Wakes the calling thread at the end, after a job's panic too: the scope then gives the panic back.
                let _end = RayonPassEnd::new(&finished, &caller);
                outcome = jobs.into_par_iter().enumerate().try_for_each(|(number, (codes, scales))| {
                    work(number, codes, scales)?;
                    let count = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_multiple_of(every) || count == total {
                        caller.unpark();
                    }
                    Ok(())
                });
            });
            let mut reported = 0;
            loop {
                let ended = finished.load(Ordering::Acquire);
                let count = done.load(Ordering::Relaxed);
                for count in (reported + 1..=count).filter(|&count| count.is_multiple_of(every) || count == total) {
                    progress(count);
                }
                reported = count;
                if ended {
                    break;
                }
                thread::park();
            }
        });
        outcome
    }
}
