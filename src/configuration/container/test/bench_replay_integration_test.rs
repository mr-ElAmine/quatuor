use std::path::PathBuf;

use mockall::predicate::{always, eq};
use rstest::rstest;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::usecases::bench::bench_use_case::BenchUseCase;
use crate::application::usecases::bench::bench_use_case::TASKS;
use crate::domain::files::files_types::FilePath;
use crate::entrypoints::cli::cli_root::cli_root_entrypoint::Command;

use crate::configuration::container::test::command_replay_fixture::CommandReplay;
use crate::test::replay_fixture::ReplayScenario;

#[rstest]
#[case::d("d-bench-8-draft")]
#[case::e("e-bench-16-draft")]
fn a_bench_scenario_dispatches_v1s_gpu_work_and_writes_v1s_token_events(#[case] name: &str) {
    let replay = CommandReplay::read(name);
    let Command::Bench(args) = replay.command() else { panic!("{name} runs `bench`") };
    // `bench` starts its clock once, times the draft, the verify and the commit of each verify cycle, and measures the
    // whole loop; each cycle of the target reads the clock once and measures three spans. Its journal line takes the
    // date and goes to --journal /dev/null.
    let (reads, cycles) = (1 + 3 * replay.scenario.verify_cycles(), replay.scenario.cycle_ends().len());
    let mut clock = MockClockService::new();
    clock.expect_unix_seconds().times(1).return_const(0_u64);
    let mut files = MockFilesService::new();
    files.expect_append_line().with(eq(FilePath::new(PathBuf::from("/dev/null"))), always()).times(1).returning(|_, _| Ok(()));
    let container = CommandReplay::container(reads + cycles, reads + 3 * cycles, clock, files);
    // `bench` renders all its tasks: e, with 16 streams, records the ids of the 16, d those of the first 8.
    let tasks = ReplayScenario::read("e-bench-16-draft").prompts();
    let prompts = replay.scenario.prompts();
    assert_eq!(prompts[..], tasks[..prompts.len()], "{name}: the prompts of the first tasks are e's");
    let tokenizer = replay.tokenizer(TASKS.iter().map(|task| (*task).to_owned()).zip(tasks));
    BenchUseCase::new(args.into_settings(), container.weights(), container.clock(), container.console(), container.journal())
        .execute(replay.tools(&tokenizer))
        .unwrap();
    replay.check();
}
