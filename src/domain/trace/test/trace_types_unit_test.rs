use crate::domain::gpu::gpu_types::Launch;
use crate::domain::trace::trace_types::BufferIds;
use crate::domain::trace::trace_types::TraceAccept;
use crate::domain::trace::trace_types::TraceBegin;
use crate::domain::trace::trace_types::TraceCommands;
use crate::domain::trace::trace_types::TraceCycle;
use crate::domain::trace::trace_types::TraceCycleEnd;
use crate::domain::trace::trace_types::TraceDispatch;
use crate::domain::trace::trace_types::TraceHeads;
use crate::domain::trace::trace_types::TraceLine;
use crate::domain::trace::trace_types::TraceSlot;
use crate::test::recordings_fixture::recording;

/// Line `number` (from 1) of `tests/recordings/v1/trace-samples.jsonl`: one V1 recording line per event type.
fn sample(number: usize) -> String {
    recording("trace-samples.jsonl").lines().nth(number - 1).unwrap().to_owned()
}

fn line(event: &TraceLine<'_>) -> String {
    serde_json::to_string(event).unwrap()
}

#[test]
fn begin_lines_equal_v1s() {
    assert_eq!(line(&TraceLine::Begin(TraceBegin::new(0, "main"))), sample(1));
    assert_eq!(line(&TraceLine::Begin(TraceBegin::new(18, "side"))), sample(2));
}

#[test]
fn a_dispatch_line_equals_v1s() {
    let buffers = [[0, 33_554_432, 0, 0], [1, 7_204_864, 8192, 1], [2, 33_554_432, 0, 2]];
    let bytes = "0000000000000000000000000000000000000000bd3786350000000000000000";
    let launch = Launch::new([4, 42, 1], [256, 1, 1], 0);
    assert_eq!(line(&TraceLine::Dispatch(TraceDispatch::new("hc_norm", false, &buffers, bytes, launch))), sample(3));
}

#[test]
fn a_dispatch_line_rounds_the_threadgroup_memory_as_v1() {
    let buffers = [[0, 9_836_216_320, 202_964_992, 3], [1, 218_103_808, 0, 4], [2, 33_554_432, 0, 2], [3, 1_064_960, 0, 5], [4, 16, 0, 6]];
    let bytes = "00200000040100002a0000000020000004010000000000000000000001000000";
    let launch = Launch::new([3, 9, 1], [256, 1, 1], 16_380);
    assert_eq!(line(&TraceLine::Dispatch(TraceDispatch::new("column_frag_q8_0_rb2_h", true, &buffers, bytes, launch))), sample(4));
}

#[test]
fn send_commit_and_wait_lines_equal_v1s() {
    assert_eq!(line(&TraceLine::Commands(TraceCommands::send(0))), sample(5));
    assert_eq!(line(&TraceLine::Commands(TraceCommands::commit(0))), sample(6));
    assert_eq!(line(&TraceLine::Commands(TraceCommands::wait(0))), sample(7));
}

#[test]
fn a_cycle_line_equals_v1s() {
    let rows: [(usize, usize, &[u32]); 8] = [
        (0, 36, &[2]),
        (1, 34, &[32, 32671, 18458, 369, 264]),
        (2, 35, &[2, 7622, 11033]),
        (3, 34, &[2, 40949, 15025, 5165, 5764, 271]),
        (4, 41, &[2]),
        (5, 37, &[2, 41382, 279]),
        (6, 35, &[2, 7703, 3284]),
        (7, 40, &[2, 13379, 6267]),
    ];
    let slots: Vec<TraceSlot<'_>> = rows.iter().map(|&(slot, pos, tokens)| TraceSlot::new(slot, pos, tokens)).collect();
    assert_eq!(line(&TraceLine::Cycle(&TraceCycle::new(TraceHeads::Every, &slots, true))), sample(8));
}

#[test]
fn cycle_end_and_accept_lines_equal_v1s() {
    assert_eq!(line(&TraceLine::CycleEnd(TraceCycleEnd::new(&[2]))), sample(9));
    assert_eq!(line(&TraceLine::Accept(TraceAccept::new(0, &[2]))), sample(10));
}

#[test]
fn heads_read_as_v1s() {
    assert_eq!(serde_json::to_string(&TraceHeads::Last).unwrap(), "\"last\"");
}

#[test]
fn ids_follow_the_first_bindings_so_swapped_bindings_swap_them() {
    let mut first = BufferIds::default();
    let mut swapped = BufferIds::default();
    assert_eq!([first.id(700, 16), first.id(500, 32), first.id(700, 16)], [Some(0), Some(1), Some(0)]);
    assert_eq!([swapped.id(500, 32), swapped.id(700, 16), swapped.id(500, 32)], [Some(0), Some(1), Some(0)]);
}

#[test]
fn an_identity_that_comes_back_with_another_length_has_no_id() {
    let mut ids = BufferIds::default();
    assert_eq!(ids.id(700, 16), Some(0));
    assert_eq!(ids.id(700, 32), None);
}
