use std::sync::Arc;

use crate::application::services::infrastructure::parallel::parallel_service::ParallelService;
use crate::application::services::infrastructure::parallel::test::parallel_mock::MockParallelInfrastructure;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::parallel_service_interface::ParallelServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn a_pass_reaches_the_adapter_once_with_progress_every_512_jobs_out_of_their_total() {
    let mut adapter = MockParallelInfrastructure::new();
    adapter.expect_for_each_disjoint().withf(|jobs, every, _, _| jobs.len() == 2 && *every == 512).times(1).returning(|jobs, _, work, progress| {
        jobs.into_iter().enumerate().try_for_each(|(number, (codes, scales))| work(number, codes, scales))?;
        progress(2);
        Ok(())
    });
    let (mut codes, mut scales) = ([0_u32; 2], [0_u16; 2]);
    let (first_codes, second_codes) = codes.split_at_mut(1);
    let (first_scales, second_scales) = scales.split_at_mut(1);
    let jobs = vec![(first_codes, first_scales), (second_codes, second_scales)];
    let mut seen = Vec::new();
    let work = |number: usize, codes: &mut [u32], _: &mut [u16]| {
        codes.fill(number as u32 + 7);
        Ok(())
    };
    ParallelService::new(Arc::new(adapter)).for_each_disjoint(jobs, &work, &mut |done, total| seen.push((done, total))).unwrap();
    assert_eq!((codes, seen), ([7, 8], vec![(2, 2)]));
}

#[test]
fn a_failure_of_the_adapter_comes_back_unchanged() {
    let mut adapter = MockParallelInfrastructure::new();
    adapter.expect_for_each_disjoint().withf(|_, every, _, _| *every == 512).times(1).returning(|_, _, _, _| Err(AppError::new(TEST_FAILED, "pool")));
    let failure = ParallelService::new(Arc::new(adapter)).for_each_disjoint(Vec::new(), &|_, _, _| Ok(()), &mut |_, _| ()).unwrap_err();
    assert_eq!(failure, AppError::new(TEST_FAILED, "pool"));
}
