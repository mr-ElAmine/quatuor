use crate::application::services::serving::queue::queue_service::QueueService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::clock::clock_types::Instant;
use crate::legacy::cli::serve::serve_until_stopped;
use crate::test::error_code_fixture::TEST_FAILED;

use crate::domain::serving::serving_types::Event;

use std::thread;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::usecases::serve::serve_use_case::ServeUseCase;
use crate::legacy::cli::Command;

use crate::legacy::cli::test::legacy_replay_fixture::LegacyReplay;

#[test]
fn scenario_g_serves_v1s_requests_through_the_scheduler() {
    let replay = LegacyReplay::read("g-serve-4-slots");
    let Command::Serve(args) = replay.command() else { panic!("g runs `serve`") };
    // The scheduler times the requests with V1's own clock; only each cycle of the target reads the shim's, once, and
    // measures three spans.
    let cycles = replay.scenario.cycle_ends().len();
    let shim = LegacyReplay::shim(cycles + 1, 3 * cycles + 3 * (1 + replay.scenario.requests().len()), MockClockService::new(), MockFilesService::new());
    let tokenizer = replay.tokenizer([replay.scenario.warm_up()]);
    let requests = replay.scenario.requests();
    let settings = args.into_settings().unwrap();
    ServeUseCase::new(&settings, shim.weights(), shim.clock(), shim.console())
        .execute(replay.tools(&tokenizer), |jobs, receiver, scheduler| {
            thread::scope(|scope| {
                // The requests in V1's order, each sent after the end of the previous one, as tools/record.py sends them.
                scope.spawn(move || {
                    for request in requests {
                        let Ok(mut answers) = jobs.submit(request.prompt, request.head, request.max_tokens, Instant::new(0.0)) else {
                            return;
                        };
                        loop {
                            match answers.next() {
                                Some(Event::Text(_)) => {}
                                Some(Event::End(_)) => break,
                                Some(Event::Error(message)) => panic!("g: the scheduler refused a request: {message}"),
                                None => return,
                            }
                        }
                    }
                });
                scheduler.run(&receiver)
            })
        })
        .unwrap();
    replay.check();
}

#[test]
fn a_fatal_scheduler_failure_unblocks_the_listener_and_drops_queued_jobs() {
    let server = tiny_http::Server::http(("127.0.0.1", 0)).unwrap();
    let (jobs, inbox) = QueueService::open();
    let mut pending = jobs.submit(vec![1], 0, 1, Instant::new(0.0)).unwrap();
    let result = serve_until_stopped(
        &server,
        || {
            assert!(server.incoming_requests().next().is_none());
        },
        move || {
            drop(inbox);
            Err(AppError::new(TEST_FAILED, "fatal cycle"))
        },
    );
    assert_eq!(result, Err(AppError::new(TEST_FAILED, "fatal cycle")));
    assert!(pending.next().is_none());
}
