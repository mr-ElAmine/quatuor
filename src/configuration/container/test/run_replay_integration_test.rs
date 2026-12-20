use rstest::rstest;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::usecases::run::run_use_case::RunUseCase;
use crate::entrypoints::cli::cli_root::cli_root_entrypoint::Command;

use crate::configuration::container::test::command_replay_fixture::CommandReplay;

/// Replays scenario `name` through the body of `run`, with a clock that expects `now` and `seconds_since` so many
/// times in the body, and once and three times in each cycle of the target, which times its inputs, its encoding and
/// its wait.
fn replay_run(name: &str, now: impl FnOnce(usize) -> usize, seconds: impl FnOnce(usize) -> usize) {
    let replay = CommandReplay::read(name);
    let Command::Run(args) = replay.command() else { panic!("{name} runs `run`") };
    let (verify, cycles) = (replay.scenario.verify_cycles(), replay.scenario.cycle_ends().len());
    let container = CommandReplay::container(now(verify) + cycles, seconds(verify) + 3 * cycles, MockClockService::new(), MockFilesService::new());
    let prompt = replay.scenario.arguments().pop().unwrap();
    let tokenizer = replay.tokenizer([(prompt, replay.scenario.prompts().remove(0))]);
    RunUseCase::new(args.into_settings(), container.weights(), container.clock(), container.console(), container.parallel())
        .execute(replay.tools(&tokenizer))
        .unwrap();
    replay.check();
}

#[test]
fn scenario_c_dispatches_v1s_gpu_work_and_writes_v1s_token_events() {
    // Without a draft, `run` reads the clock at the load, the prompt and the generation, and measures four spans.
    replay_run("c-run-nodraft", |_| 3, |_| 4);
}

#[rstest]
#[case::a("a-run-draft")]
#[case::b("b-run-draft-exact")]
#[case::f("f-run-long-draft")]
fn a_scenario_with_a_draft_dispatches_v1s_gpu_work_and_writes_v1s_token_events(#[case] name: &str) {
    // With a draft, `run` times the two loads and the prompt, then the draft, the verify and the commit of each verify
    // cycle, and the generation: as many reads of the clock as spans measured.
    replay_run(name, |verify| 4 + 3 * verify, |verify| 4 + 3 * verify);
}
