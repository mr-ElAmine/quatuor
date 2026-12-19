use std::mem;
use std::sync::Arc;

use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

/// The kernel the tests dispatch.
pub const ARGMAX: Kernel = Kernel::Model(ModelKernel::Argmax);

/// A service over a mock whose pipelines allow `max_threads` threads per group, and the calls the mock receives.
pub fn service(max_threads: u32, recorder: Option<GpuRecorderService>) -> (GpuService<GpuInfrastructureMock>, GpuCalls) {
    let calls = GpuCalls::default();
    (GpuService::new(GpuInfrastructureMock::new(Arc::clone(&calls), max_threads), recorder), calls)
}

/// Takes the calls recorded so far.
pub fn taken(calls: &GpuCalls) -> Vec<GpuCall> {
    mem::take(&mut *calls.lock().unwrap())
}

/// The launch of the tests' dispatches: 2 groups of 32 threads.
pub fn launch() -> Launch {
    Launch::linear(2, 32)
}
