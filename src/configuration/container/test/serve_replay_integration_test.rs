use crate::domain::clock::clock_types::Instant;

use crate::domain::serving::serving_types::Event;

use crate::infrastructure::server::tiny_http::test::client_fixture::with_client;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::usecases::serve::serve_use_case::ServeUseCase;
use crate::entrypoints::cli::cli_root::cli_root_entrypoint::Command;

use crate::configuration::container::test::command_replay_fixture::CommandReplay;

#[test]
fn scenario_g_serves_v1s_requests_through_the_scheduler() {
    let replay = CommandReplay::read("g-serve-4-slots");
    let Command::Serve(args) = replay.command() else { panic!("g runs `serve`") };
    // The scheduler times the requests with V1's own clock; only each cycle of the target reads the container's, once, and
    // measures three spans.
    let cycles = replay.scenario.cycle_ends().len();
    let container =
        CommandReplay::container(cycles + 1, 3 * cycles + 3 * (1 + replay.scenario.requests().len()), MockClockService::new(), MockFilesService::new());
    let tokenizer = replay.tokenizer([replay.scenario.warm_up()]);
    let requests = replay.scenario.requests();
    let settings = args.into_settings().unwrap();
    ServeUseCase::new(&settings, container.weights(), container.clock(), container.console())
        .execute(replay.tools(&tokenizer), |jobs, receiver, scheduler| {
            // The requests in V1's order, each sent after the end of the previous one, as tools/record.py sends them.
            with_client(
                move || {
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
                },
                move || scheduler.run(&receiver),
            )
        })
        .unwrap();
    replay.check();
}
