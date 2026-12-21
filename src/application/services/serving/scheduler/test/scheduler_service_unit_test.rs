use std::collections::BTreeMap;

use crate::application::services::decoding::decoder::test::decoder_scripted_mock::{Call, DecoderScriptedMock};
use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::tokenizer::test::tokenizer_mock::TokenizerPromptsMock;
use crate::application::services::serving::queue::queue_service::QueueService;
use crate::application::services::serving::scheduler::scheduler_service::SchedulerService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::clock::clock_types::Instant;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::serving::serving_types::Event;
use crate::test::error_code_fixture::TEST_FAILED;
use crate::test::fixed_clock_mock::FixedClock;

fn tokenizer() -> TokenizerPromptsMock {
    let tokens = BTreeMap::from([("<|endoftext|>".to_owned(), 9), ("<|im_end|>".to_owned(), 10)]);
    TokenizerPromptsMock::new(BTreeMap::new(), tokens, 11)
}

#[test]
fn invalid_requests_are_rejected_and_a_fatal_cycle_releases_active_and_queued_clients() {
    let tokenizer = tokenizer();
    let mut decoder = DecoderScriptedMock { histories: vec![vec![3]], cycle_error: Some(AppError::new(TEST_FAILED, "fatal cycle")), ..Default::default() };
    let scheduler = SchedulerService::new(&mut decoder, &FixedClock, &tokenizer, 1, D_BLOCK + 3, None).unwrap();
    let (queue, inbox) = QueueService::open();
    let request = |prompt| queue.submit(prompt, 0, 1, Instant::new(0.0), None, None).unwrap();
    let mut empty = request(Vec::new());
    let mut full = request(vec![1, 2, 3]);
    let mut active = request(vec![3, 4]);
    let mut queued = request(vec![3, 5]);
    drop(queue);
    let result = scheduler.run(&inbox);
    drop(inbox);
    assert_eq!(result, Err(AppError::new(TEST_FAILED, "fatal cycle")));
    assert_eq!(decoder.calls, [Call::Prefetch(2..2), Call::Cycle(vec![(0, 4)], false, Heads::Last)]);
    for (stream, count) in [(&mut empty, 0), (&mut full, 3)] {
        let Some(Event::Error(message)) = stream.next() else { panic!("missing rejection") };
        assert_eq!(message, format!("the prompt has {count} tokens; a slot holds {} positions", D_BLOCK + 3));
        assert!(stream.next().is_none());
    }
    assert!(active.next().is_none());
    assert!(queued.next().is_none());
}

#[rstest::rstest]
#[case(true)]
#[case(false)]
fn an_idle_wave_is_ordered_by_user_then_by_input(#[case] identified: bool) {
    let tokenizer = tokenizer();
    let mut decoder = DecoderScriptedMock { histories: vec![vec![3]; 16], cycle_error: Some(AppError::new(TEST_FAILED, "stop")), ..Default::default() };
    let mut clock = MockClockService::new();
    clock.expect_sleep().never();
    clock.expect_seconds_since().times(16).return_const(0.0);
    let scheduler = SchedulerService::new(&mut decoder, &clock, &tokenizer, 16, D_BLOCK + 3, None).unwrap();
    let (queue, inbox) = QueueService::open();
    for token in (0..16).map(|i| (i * 7) % 16) {
        let user = identified.then(|| format!("agent-{:02}", 15 - token));
        queue.submit(vec![3, token], 0, 1, Instant::new(0.0), user, None).unwrap();
    }
    drop(queue);
    assert_eq!(scheduler.run(&inbox), Err(AppError::new(TEST_FAILED, "stop")));
    let rows = (0..16).map(|i| (i as usize, if identified { 15 - i } else { i })).collect();
    assert_eq!(decoder.calls.last(), Some(&Call::Cycle(rows, false, Heads::Last)));
}
