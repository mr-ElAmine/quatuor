use rstest::rstest;

use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::model::target::target_error_code::TARGET_ROWS_INVALID;
use crate::application::services::model::target::target_error_code::TARGET_VERIFY_MISSING;
use crate::application::services::model::target::test::target_model_fixture;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::gpu::gpu_types::GpuQueue;

/// V1's failure of a commit that follows no verify cycle.
fn unverified() -> (ErrorCode, String) {
    (TARGET_VERIFY_MISSING, String::from("Error: the last cycle verified no draft"))
}

#[test]
fn a_commit_after_no_verify_cycle_fails_with_v1_s_text() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 256);
    let clock = target_model_fixture::clock();
    assert_eq!(target_model_fixture::failure(model.commit(&mut gpu, &[(0, 1)])), unverified());
    model.cycle(&mut gpu, &clock, &[(0, 1)], false, Heads::Last).unwrap();
    assert_eq!(target_model_fixture::failure(model.commit(&mut gpu, &[(0, 1)])), unverified());
}

#[test]
fn a_commit_of_more_rows_than_a_slot_ran_fails_with_v1_s_text_and_leaves_nothing_to_commit() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 256);
    model.cycle(&mut gpu, &target_model_fixture::clock(), &[(0, 1), (0, 2)], true, Heads::Every).unwrap();
    let refused = model.commit(&mut gpu, &[(0, 3)]);
    assert_eq!(target_model_fixture::failure(refused), (TARGET_ROWS_INVALID, String::from("Error: slot 0 ran 2 rows, not 3")));
    // V1 took the verified groups first: they are gone after a failed commit too.
    assert_eq!(target_model_fixture::failure(model.commit(&mut gpu, &[(0, 1)])), unverified());
}

#[rstest]
#[case::seven_slots_on_the_main_queue(7, GpuQueue::Main)]
#[case::eight_slots_on_the_side_queue(8, GpuQueue::Side)]
fn a_commit_runs_on_the_side_queue_from_8_slots_and_the_next_settle_waits_for_it(#[case] slots: usize, #[case] queue: GpuQueue) {
    let file = TargetFileManifestMock::read();
    let (mut gpu, calls, mut model) = target_model_fixture::target(&file, slots, 256);
    let rows: Vec<(usize, u32)> = (0..slots).map(|slot| (slot, 1)).collect();
    model.cycle(&mut gpu, &target_model_fixture::clock(), &rows, true, Heads::Every).unwrap();
    let kept: Vec<(usize, usize)> = (0..slots).map(|slot| (slot, 1)).collect();
    gpu_service_fixture::taken(&calls);
    model.commit(&mut gpu, &kept).unwrap();
    let commit = gpu_service_fixture::taken(&calls);
    assert_eq!(commit.first(), Some(&GpuCall::Open(queue, None)));
    assert!(matches!(commit.last(), Some(GpuCall::Submit(_))), "the commit is left running: {:?}", commit.last());
    model.settle(&mut gpu).unwrap();
    assert!(matches!(gpu_service_fixture::taken(&calls)[..], [GpuCall::Wait(_)]), "the next settle waits for the commit");
}
