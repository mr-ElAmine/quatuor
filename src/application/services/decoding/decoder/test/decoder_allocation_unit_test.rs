use crate::application::services::decoding::speculation::speculation_service::SpeculationService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::test::gpu_replay_mock::GpuReplayMock;
use crate::application::services::infrastructure::parallel::test::parallel_fixture;
use crate::application::services::model::draft_file::test::draft_file_manifest_mock::DraftFileManifestMock;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::clock::clock_types::Instant;
use crate::domain::decoding::decoding_constants::DRAFT_VOCAB;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use std::sync::Arc;

struct FixedClock;
impl ClockServiceInterface for FixedClock {
    fn now(&self) -> Instant {
        Instant::new(0.0)
    }
    fn seconds_since(&self, _: Instant) -> f64 {
        0.0
    }
    fn unix_seconds(&self) -> u64 {
        panic!("no wall time while decoding")
    }
    fn sleep(&self, _: f64) {
        panic!("no sleep while decoding")
    }
}

#[test]
fn ten_warm_steps_with_four_full_draft_blocks_allocate_nothing() {
    let gpu = GpuService::new(GpuReplayMock::zeroed(), None);
    let file = TargetFileManifestMock::read();
    let draft = DraftFileManifestMock::read(true);
    let weights = WeightsService::new(Arc::new(parallel_fixture::passes_in_order(2)));
    let loader = ModelLoadingService::new(&weights, &file, Arc::new(FixedClock), 4, 256);
    let mut decoder = loader.load(gpu, Vec::new(), draft.config().targets().to_vec(), |_| ()).unwrap();
    loader.draft(&mut decoder, &draft, DRAFT_VOCAB).unwrap();
    let mut speculation = SpeculationService::default();
    let mut step = || {
        speculation.step(&mut decoder, &[(0, 0), (1, 0), (2, 0), (3, 0)], 0.0, Some(&FixedClock)).unwrap();
        assert_eq!(speculation.rows(), 4 * D_BLOCK);
        assert_eq!(speculation.fresh().map(|(_, tokens)| tokens.len()).sum::<usize>(), 4 * D_BLOCK);
    };
    for _ in 0..3 {
        step();
    }
    let counted = allocation_counter::measure(|| {
        for _ in 0..10 {
            step();
        }
    });
    assert_eq!(counted.count_total, 0, "{counted:?}");
}
