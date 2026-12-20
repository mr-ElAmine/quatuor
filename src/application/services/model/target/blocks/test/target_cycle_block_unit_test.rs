use rstest::rstest;

use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::application::services::model::target::target_error_code::TARGET_COMMIT_MISSING;
use crate::application::services::model::target::target_error_code::TARGET_CONTEXT_EXCEEDED;
use crate::application::services::model::target::target_error_code::TARGET_ROWS_INVALID;
use crate::application::services::model::target::target_error_code::TARGET_SLOT_INVALID;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::test::target_model_fixture;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::decoding::decoding_types::Heads;

/// The code and the block report of the failure of a cycle on `rows`, over 2 slots of 256 positions, after a cycle on
/// `before` (none when it is empty) that verifies a draft when `verified`.
fn refused(before: &[(usize, u32)], verified: bool, rows: &[(usize, u32)], verify: bool, heads: Heads) -> (ErrorCode, String) {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 256);
    let clock = target_model_fixture::clock();
    if !before.is_empty() {
        model.cycle(&mut gpu, &clock, before, verified, if verified { Heads::Every } else { Heads::Last }).unwrap();
    }
    target_model_fixture::failure(model.cycle(&mut gpu, &clock, rows, verify, heads))
}

#[rstest]
#[case::no_row(vec![], false, Heads::Last, TARGET_ROWS_INVALID, "a cycle runs 1 to 1024 rows")]
#[case::more_rows_than_a_cycle_holds(vec![(0, 1); 1025], false, Heads::Last, TARGET_ROWS_INVALID, "a cycle runs 1 to 1024 rows")]
#[case::a_verify_cycle_past_128_rows(vec![(0, 1); 129], true, Heads::Every, TARGET_ROWS_INVALID, "a cycle that verifies or gets the head on every row runs at most 128 rows")]
#[case::every_head_past_128_rows(vec![(0, 1); 129], false, Heads::Every, TARGET_ROWS_INVALID, "a cycle that verifies or gets the head on every row runs at most 128 rows")]
#[case::a_slot_past_the_last(vec![(0, 1), (2, 1)], false, Heads::Last, TARGET_SLOT_INVALID, "no slot 2")]
#[case::the_rows_of_a_stream_apart(vec![(0, 1), (1, 1), (0, 1)], false, Heads::Last, TARGET_ROWS_INVALID, "the rows of a stream must be consecutive")]
fn a_cycle_refuses_its_rows_with_v1_s_text(
    #[case] rows: Vec<(usize, u32)>,
    #[case] verify: bool,
    #[case] heads: Heads,
    #[case] code: ErrorCode,
    #[case] text: &str,
) {
    assert_eq!(refused(&[], false, &rows, verify, heads), (code, format!("Error: {text}")));
}

#[test]
fn a_cycle_past_the_context_of_a_slot_fails_with_v1_s_text() {
    let full = (TARGET_CONTEXT_EXCEEDED, String::from("Error: slot 0 is full (256 positions)"));
    assert_eq!(refused(&[(0, 1); 256], false, &[(1, 1), (0, 1)], false, Heads::Last), full);
}

#[test]
fn a_cycle_after_a_verify_cycle_that_no_commit_kept_fails_with_v1_s_text() {
    let uncommitted = (TARGET_COMMIT_MISSING, String::from("Error: the last cycle verified a draft: commit it first"));
    assert_eq!(refused(&[(0, 1), (0, 2)], true, &[(1, 3)], false, Heads::Last), uncommitted);
}

/// The address and the capacity of each host buffer that a cycle, a commit or a prefetch refills: the same after them
/// when none of them reallocated.
fn reserved(model: &TargetModelService<'_, GpuInfrastructureMock>) -> Vec<(usize, usize)> {
    let scratch = &model.scratch;
    let mut reserved: Vec<(usize, usize)> = model.history.iter().map(|history| (history.as_ptr().addr(), history.capacity())).collect();
    reserved.extend([
        (model.verified.as_ptr().addr(), model.verified.capacity()),
        (scratch.lengths.as_ptr().addr(), scratch.lengths.capacity()),
        (scratch.groups.as_ptr().addr(), scratch.groups.capacity()),
        (scratch.infos.as_ptr().addr(), scratch.infos.capacity()),
        (scratch.last.as_ptr().addr(), scratch.last.capacity()),
        (scratch.tokens.as_ptr().addr(), scratch.tokens.capacity()),
        (scratch.row.as_ptr().addr(), scratch.row.capacity()),
        (scratch.ple_rows.as_ptr().addr(), scratch.ple_rows.capacity()),
        (scratch.table_rows.as_ptr().addr(), scratch.table_rows.capacity()),
    ]);
    reserved
}

#[test]
fn cycles_commits_and_prefetches_refill_the_buffers_reserved_at_load_in_place() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 2048);
    let clock = target_model_fixture::clock();
    let at_load = reserved(&model);
    assert_eq!(model.history.iter().map(Vec::capacity).collect::<Vec<_>>(), [2048, 2048]);
    // A prompt cycle of the most rows, then a verify cycle of the most rows over both slots, its commit, a prefetch of
    // a whole cycle and a cycle of one row per slot.
    assert_eq!(model.cycle(&mut gpu, &clock, &[(0, 1); 1024], false, Heads::Last).unwrap().1, [0]);
    let verify: Vec<(usize, u32)> = (0..128).map(|row| (row / 64, 2)).collect();
    assert_eq!(model.cycle(&mut gpu, &clock, &verify, true, Heads::Every).unwrap().1.len(), 128);
    model.commit(&mut gpu, &[(0, 10), (1, 64)]).unwrap();
    model.prefetch(&[3; 1024], 0..1024).unwrap();
    assert_eq!(model.cycle(&mut gpu, &clock, &[(0, 4), (1, 4)], false, Heads::Last).unwrap().1, [0, 0]);
    assert_eq!(model.history.iter().map(Vec::len).collect::<Vec<_>>(), [1024 + 10 + 1, 64 + 1]);
    assert_eq!(reserved(&model), at_load);
}
