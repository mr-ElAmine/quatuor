use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::legacy::cli::Command;
use crate::legacy::cli::serve::serve;
use crate::legacy::cli::test::legacy_replay_fixture::LegacyReplay;
use crate::legacy::serve::scheduler::{Event, Job};

#[test]
fn scenario_g_serves_v1s_requests_through_the_scheduler() {
    let replay = LegacyReplay::read("g-serve-4-slots");
    let Command::Serve(args) = replay.command() else { panic!("g runs `serve`") };
    // The scheduler times the requests with V1's own clock; only each cycle of the target reads the shim's, once, and
    // measures three spans.
    let cycles = replay.scenario.cycle_ends().len();
    let shim = LegacyReplay::shim(cycles, 3 * cycles, MockClockService::new(), MockFilesService::new());
    let tokenizer = replay.tokenizer([replay.scenario.warm_up()]);
    let requests = replay.scenario.requests();
    serve(&args, &shim, replay.tools(&tokenizer), |scheduler| {
        let (jobs, receiver) = mpsc::channel();
        thread::scope(|scope| {
            // The requests in V1's order, each sent after the end of the previous one, as tools/record.py sends them.
            scope.spawn(move || {
                for request in requests {
                    let (events, answers) = mpsc::channel();
                    let job = Job { prompt: request.prompt, head: request.head, max_tokens: request.max_tokens, events, received: Instant::now() };
                    // A closed queue means that the scheduler failed: its error ends the test.
                    if jobs.send(job).is_err() {
                        return;
                    }
                    loop {
                        match answers.recv() {
                            Ok(Event::Text(_)) => {}
                            Ok(Event::End(_)) => break,
                            Ok(Event::Error(message)) => panic!("g: the scheduler refused a request: {message}"),
                            Err(_) => return,
                        }
                    }
                }
            });
            scheduler.run(receiver)
        })
    })
    .unwrap();
    replay.check();
}
