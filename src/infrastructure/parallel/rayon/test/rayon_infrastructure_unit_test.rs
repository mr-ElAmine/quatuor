use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::parallel_infrastructure_interface::ParallelInfrastructureInterface;
use crate::infrastructure::parallel::rayon::rayon_infrastructure::RayonInfrastructure;
use crate::test::error_code_fixture::TEST_FAILED;

/// One job's slices: `words` code words and one scale, cut from `codes` and `scales` in order.
fn jobs<'a>(codes: &'a mut [u32], scales: &'a mut [u16], words: usize) -> Vec<(&'a mut [u32], &'a mut [u16])> {
    codes.chunks_mut(words).zip(scales.chunks_mut(1)).collect()
}

#[test]
fn every_job_writes_its_own_slices() {
    let (mut codes, mut scales) = (vec![0_u32; 3 * 1100], vec![0_u16; 1100]);
    let work = |number: usize, codes: &mut [u32], scales: &mut [u16]| {
        codes.fill(number as u32 + 1);
        scales.fill(number as u16 + 1);
        Ok(())
    };
    RayonInfrastructure.for_each_disjoint(jobs(&mut codes, &mut scales, 3), 512, &work, &mut |_| ()).unwrap();
    assert!(codes.chunks(3).zip(1..).all(|(job, number)| job == [number; 3]));
    assert!(scales.iter().zip(1..).all(|(&scale, number)| scale == number));
}

#[test]
fn progress_comes_every_512_jobs_and_at_the_end_on_the_calling_thread() {
    let (mut codes, mut scales) = (vec![0_u32; 1100], vec![0_u16; 1100]);
    let caller = std::thread::current().id();
    let mut seen = Vec::new();
    let mut progress = |done: usize| seen.push((done, std::thread::current().id() == caller));
    RayonInfrastructure.for_each_disjoint(jobs(&mut codes, &mut scales, 1), 512, &|_, _, _| Ok(()), &mut progress).unwrap();
    assert_eq!(seen, [(512, true), (1024, true), (1100, true)]);
}

#[test]
fn no_job_reports_no_progress() {
    let mut seen = Vec::new();
    RayonInfrastructure.for_each_disjoint(Vec::new(), 512, &|_, _, _| Ok(()), &mut |done| seen.push(done)).unwrap();
    assert_eq!(seen, Vec::<usize>::new());
}

#[test]
fn a_failed_job_ends_the_pass_with_its_error() {
    let (mut codes, mut scales) = (vec![0_u32; 64], vec![0_u16; 64]);
    let work = |number: usize, _: &mut [u32], _: &mut [u16]| if number == 40 { Err(AppError::new(TEST_FAILED, "job 40")) } else { Ok(()) };
    let failure = RayonInfrastructure.for_each_disjoint(jobs(&mut codes, &mut scales, 1), 512, &work, &mut |_| ()).unwrap_err();
    assert_eq!(failure, AppError::new(TEST_FAILED, "job 40"));
}

#[test]
#[should_panic(expected = "job 40 panics")]
fn a_panicking_job_wakes_the_caller_and_panics_there() {
    // Before the pass's end woke the caller on unwinding too, this test slept forever.
    let (mut codes, mut scales) = (vec![0_u32; 64], vec![0_u16; 64]);
    let work = |number: usize, _: &mut [u32], _: &mut [u16]| if number == 40 { panic!("job 40 panics") } else { Ok(()) };
    let outcome = RayonInfrastructure.for_each_disjoint(jobs(&mut codes, &mut scales, 1), 512, &work, &mut |_| ());
    panic!("the pass returned {outcome:?} after a job panicked");
}
