use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};
use clap::Parser;
use mockall::predicate::eq;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::{FileWriterCall, FileWriterCalls, FileWriterMock, MockFilesService};
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::test::gpu_replay_mock::GpuReplayMock;
use crate::application::services::infrastructure::parallel::parallel_service::ParallelService;
use crate::application::services::infrastructure::tokenizer::test::tokenizer_mock::TokenizerPromptsMock;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::infrastructure::parallel::rayon::rayon_infrastructure::RayonInfrastructure;
use crate::legacy::cli::run::generate;
use crate::legacy::cli::tools::{LegacyOpener, LegacyTools};
use crate::legacy::cli::{Cli, Command};
use crate::legacy::test::legacy_shim_fixture::shim;
use crate::test::replay_fixture::ReplayScenario;

/// The replay's late tools: no draft folder, and a GPU mock that gives back the scenario's greedy tokens.
struct ReplayOpener {
    cycle_ends: Vec<Vec<u32>>,
}

impl LegacyOpener for ReplayOpener {
    type Adapter = GpuReplayMock;

    fn open_draft(&self, dir: &Path, _quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>> {
        bail!("this replay has no draft folder, not even {}", dir.display())
    }

    fn adapter(&self) -> Result<GpuReplayMock> {
        Ok(GpuReplayMock::new(self.cycle_ends.clone()))
    }
}

#[test]
fn scenario_c_dispatches_v1s_gpu_work_and_writes_v1s_token_events() {
    let scenario = ReplayScenario::read("c-run-nodraft");
    let arguments = scenario.arguments();
    let Command::Run(args) = Cli::try_parse_from(&arguments).unwrap().command else { panic!("scenario c runs `run`") };
    // A fixed clock: `run` reads it at the load, the prompt and the generation, and measures four spans.
    let mut clock = MockClockService::new();
    clock.expect_now().times(3).return_const(Instant::new(0.0));
    clock.expect_seconds_since().with(eq(Instant::new(0.0))).times(4).return_const(0.0);
    let shim = shim(clock, MockFilesService::new(), Arc::new(ParallelService::new(Arc::new(RayonInfrastructure))));
    let mut tokens = scenario.special_ids();
    let eos = tokens.remove("eos").unwrap();
    let prompt = arguments.last().unwrap().clone();
    let tokenizer = TokenizerPromptsMock::new(BTreeMap::from([(prompt, scenario.prompts().remove(0))]), tokens, eos);
    let target = TargetFileManifestMock::read();
    let calls = FileWriterCalls::default();
    let recorder = GpuRecorderService::new(Box::new(FileWriterMock::new(Arc::clone(&calls))));
    let opener = ReplayOpener { cycle_ends: scenario.cycle_ends() };
    generate(&args, &shim, LegacyTools { recorder: Some(recorder), target_file: &target, gguf: None, tokenizer: &tokenizer, opener: &opener }).unwrap();
    let lines: Vec<String> = calls
        .lock()
        .unwrap()
        .iter()
        .filter_map(|call| match call {
            FileWriterCall::Line(line) => Some(line.clone()),
            FileWriterCall::Flush => None,
        })
        .collect();
    scenario.check(&lines);
}
