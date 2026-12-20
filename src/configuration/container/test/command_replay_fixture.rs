use std::path::Path;
use std::sync::Arc;

use crate::application::services::model::loading::engine_tools_types::EngineTools;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::model_opener_service_interface::ModelOpenerServiceInterface;

use mockall::predicate::eq;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::{FileWriterCall, FileWriterCalls, FileWriterMock, MockFilesService};
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::test::gpu_replay_mock::GpuReplayMock;
use crate::application::services::infrastructure::parallel::parallel_service::ParallelService;
use crate::application::services::infrastructure::tokenizer::test::tokenizer_mock::TokenizerPromptsMock;
use crate::application::services::model::draft_file::test::draft_file_manifest_mock::DraftFileManifestMock;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::infrastructure::parallel::rayon::rayon_infrastructure::RayonInfrastructure;

use crate::entrypoints::cli::cli_root::cli_root_entrypoint::{CliRootEntrypoint, Command};

use crate::configuration::container::app_container::AppContainer;
use crate::configuration::container::test::app_container_fixture::container;

use crate::test::replay_fixture::ReplayScenario;

/// The late tools of a replay: the draft of `tests/model/draft.manifest.json` for any draft folder, and a GPU mock
/// that gives back the scenario's readbacks.
pub struct ReplayOpener {
    cycle_ends: Vec<Vec<u32>>,
    draws: Vec<Vec<Vec<u32>>>,
}

impl ModelOpenerServiceInterface for ReplayOpener {
    type Adapter = GpuReplayMock;

    fn open_draft(&self, _dir: &Path, quantize: bool) -> Result<Box<dyn DraftFileServiceInterface>, AppError> {
        Ok(Box::new(DraftFileManifestMock::read(quantize)))
    }

    fn adapter(&self) -> Result<GpuReplayMock, AppError> {
        Ok(GpuReplayMock::new(self.cycle_ends.clone(), self.draws.clone()))
    }
}

/// One scenario's replay through a command: the scenario, its target and late tools, and the lines its
/// recorder writes into memory.
pub struct CommandReplay {
    pub scenario: ReplayScenario,
    target: TargetFileManifestMock,
    opener: ReplayOpener,
    calls: FileWriterCalls,
}

impl CommandReplay {
    /// The replay of scenario `name`, such as `a-run-draft`.
    pub fn read(name: &str) -> Self {
        let scenario = ReplayScenario::read(name);
        let opener = ReplayOpener { cycle_ends: scenario.cycle_ends(), draws: scenario.draws() };
        Self { scenario, target: TargetFileManifestMock::read(), opener, calls: FileWriterCalls::default() }
    }

    /// The scenario's command, parsed as the command line.
    pub fn command(&self) -> Command {
        CliRootEntrypoint::replay(self.scenario.arguments())
    }

    /// A container over a fixed clock that expects `now` and `seconds_since` exactly so many times, over `files`, and over
    /// the real parallel service (its jobs repack nothing).
    pub fn container(now: usize, seconds: usize, mut clock: MockClockService, files: MockFilesService) -> AppContainer {
        clock.expect_now().times(now).return_const(Instant::new(0.0));
        clock.expect_seconds_since().with(eq(Instant::new(0.0))).times(seconds).return_const(0.0);
        container(clock, files, Arc::new(ParallelService::new(Arc::new(RayonInfrastructure))))
    }

    /// A tokenizer that gives each of these texts its ids, and the special tokens of `prompts.json` theirs.
    pub fn tokenizer(&self, prompts: impl IntoIterator<Item = (String, Vec<u32>)>) -> TokenizerPromptsMock {
        let mut tokens = self.scenario.special_ids();
        let eos = tokens.remove("eos").unwrap();
        TokenizerPromptsMock::new(prompts.into_iter().collect(), tokens, eos)
    }

    /// The tools of the command body: a recorder into memory, the target's manifest, `tokenizer`, the late tools.
    pub fn tools<'a>(&'a self, tokenizer: &'a TokenizerPromptsMock) -> EngineTools<'a, ReplayOpener> {
        let recorder = GpuRecorderService::new(Box::new(FileWriterMock::new(Arc::clone(&self.calls))));
        EngineTools::new(Some(recorder), &self.target, None, tokenizer, &self.opener)
    }

    /// Fails unless the recorder wrote V1's lines (`ReplayScenario::check`).
    pub fn check(&self) {
        let calls = self.calls.lock().unwrap();
        let lines: Vec<String> = calls
            .iter()
            .filter_map(|call| match call {
                FileWriterCall::Line(line) => Some(line.clone()),
                FileWriterCall::Flush => None,
            })
            .collect();
        self.scenario.check(&lines);
    }
}
