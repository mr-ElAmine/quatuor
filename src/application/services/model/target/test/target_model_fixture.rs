use std::sync::Arc;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::infrastructure::parallel::test::parallel_fixture;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::clock::clock_types::Instant;

/// The target of `file` for `slots` streams of `context` positions, loaded on `GpuInfrastructureMock` as the replays
/// load theirs (zero-filled buffers that the system commits on first touch, so the weight arenas cost no memory; the
/// manifest's repack leaves them alone) by a weights service that runs its jobs in order, and the calls the mock
/// receives.
pub fn target(
    file: &TargetFileManifestMock,
    slots: usize,
    context: usize,
) -> (GpuService<GpuInfrastructureMock>, GpuCalls, TargetModelService<'_, GpuInfrastructureMock>) {
    let (mut gpu, calls) = gpu_service_fixture::service(1024, None);
    let model = load(&mut gpu, file, slots, context);
    (gpu, calls, model)
}

/// The target of `file` for `slots` streams of `context` positions, loaded on `gpu` as `target` loads it.
pub fn load<'f>(
    gpu: &mut GpuService<GpuInfrastructureMock>,
    file: &'f TargetFileManifestMock,
    slots: usize,
    context: usize,
) -> TargetModelService<'f, GpuInfrastructureMock> {
    let weights = WeightsService::new(Arc::new(parallel_fixture::in_order()));
    TargetLoaderService::new(&weights).load(gpu, file, slots, context, Vec::new(), Vec::new(), &mut |_| ()).unwrap()
}

/// A clock that stands still: a cycle reads it once and measures three spans of no time.
pub fn clock() -> MockClockService {
    let mut clock = MockClockService::new();
    clock.expect_now().return_const(Instant::new(0.0));
    clock.expect_seconds_since().return_const(0.0);
    clock
}

/// The code and the block report of the failure of `result`, which must fail.
pub fn failure<T>(result: Result<T, AppError>) -> (ErrorCode, String) {
    let Err(error) = result else { panic!("the call succeeded") };
    (error.code(), error.report_block())
}
