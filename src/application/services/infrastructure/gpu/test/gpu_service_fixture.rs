use std::collections::BTreeMap;
use std::fs;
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

/// The most threads per group of each production kernel on the M2 Pro, by name; the catalog live test writes it.
const LIMITS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/metal/kernel-limits.m2-pro.json");

/// The kernel the tests dispatch.
pub const ARGMAX: Kernel = Kernel::Model(ModelKernel::Argmax);

/// A service over a mock whose pipelines allow `max_threads` threads per group, and the calls the mock receives.
pub fn service(max_threads: u32, recorder: Option<GpuRecorderService>) -> (GpuService<GpuInfrastructureMock>, GpuCalls) {
    let calls = GpuCalls::default();
    (GpuService::new(GpuInfrastructureMock::new(Arc::clone(&calls), max_threads), recorder), calls)
}

/// The thread limit of each production kernel on the M2 Pro, by name: what the replay's pipelines and the thread-limit
/// property's get.
pub fn m2_pro_limits() -> BTreeMap<String, u32> {
    m2_pro_resources().into_iter().map(|(name, (threads, _))| (name, threads)).collect()
}

pub fn m2_pro_resources() -> BTreeMap<String, (u32, usize)> {
    let text = fs::read_to_string(LIMITS).expect("tests/metal/kernel-limits.m2-pro.json is missing: run make live");
    serde_json::from_str(&text).expect("the kernel limits give threads and static bytes")
}

/// Takes the calls recorded so far.
pub fn taken(calls: &GpuCalls) -> Vec<GpuCall> {
    mem::take(&mut *calls.lock().unwrap())
}

/// The launch of the tests' dispatches: 2 groups of 32 threads.
pub fn launch() -> Launch {
    Launch::linear(2, 32)
}

/// The parameter bytes of a dispatch, read as 32-bit words (the column kernels' parameters are eight of them).
pub fn words(params: &[u8]) -> Vec<u32> {
    params.as_chunks::<4>().0.iter().map(|word| bytemuck::cast::<[u8; 4], u32>(*word)).collect()
}
