use std::collections::BTreeMap;
use std::sync::Arc;

use rstest::rstest;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::model::target::test::target_model_fixture;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::Heads;

/// The most bytes of threadgroup memory a threadgroup may have on the M2 Pro (`maxThreadgroupMemoryLength`). The
/// kernels that take threadgroup memory at dispatch declare none of their own (`kernels/production/column.metal`), so
/// the launch's bytes, rounded up to 16 as the Metal adapter binds them, are all of it; the catalog live test builds
/// every other kernel, and a pipeline does not build past this limit.
const THREADGROUP_BYTES: usize = 32 * 1024;

/// The positions of the one stream: the rows of many cycles fit between two resets, and past 2048 positions the rows
/// attend through the indexer, whose kernels the cycles reach too.
const CONTEXT: usize = 65_536;

/// Checks the launch of each dispatch recorded since the last call against the M2 Pro's limits of its kernel, for a
/// cycle of `rows` rows. `kernels` holds the name and the thread limit of each pipeline built so far, by number, as
/// the mock numbers them. Returns the number of dispatches checked.
fn check(calls: &GpuCalls, limits: &BTreeMap<String, u32>, kernels: &mut Vec<(String, usize)>, rows: usize) -> usize {
    let mut dispatches = 0;
    for call in gpu_service_fixture::taken(calls) {
        if let GpuCall::Pipeline(_, name) = call {
            let max = limits.get(&name).map(|&max| max as usize);
            kernels.push((name, max.expect("the target dispatches only the production kernels of the limits file")));
        } else if let GpuCall::Dispatch(_, pipeline, _, _, launch) = call {
            let (name, max) = &kernels[pipeline];
            let threads = launch.threads().iter().product::<usize>();
            assert!(threads <= *max, "{name} at {rows} rows: {threads} threads per group, at most {max}");
            let bytes = launch.shared().next_multiple_of(16);
            assert!(bytes <= THREADGROUP_BYTES, "{name} at {rows} rows: {bytes} bytes of threadgroup memory, at most {THREADGROUP_BYTES}");
            dispatches += 1;
        }
    }
    dispatches
}

/// Every launch that the target computes, through its blocks and the linear service, fits the M2 Pro's limits of its
/// kernel: for every row count of a cycle that gets the head on its last row, and of a verify cycle that gets it on
/// every row and its commit, in the four engine modes (half experts on or off, half dense on or off) at the default
/// tile rows. The pipelines get the limits of `tests/metal/kernel-limits.m2-pro.json`, which the launches that follow
/// a kernel's limit read back; the draft joins at S11.
#[rstest]
#[case::exact(false, false)]
#[case::default(true, false)]
#[case::exact_half_dense(false, true)]
#[case::default_half_dense(true, true)]
fn every_launch_of_the_target_fits_the_m2_pro_limits_of_its_kernel_from_1_to_1024_rows(#[case] half_experts: bool, #[case] half_dense: bool) {
    let limits = gpu_service_fixture::m2_pro_limits();
    let calls = GpuCalls::default();
    // A kernel missing from the file gets no thread: the service refuses its dispatch.
    let mut gpu = GpuService::new(GpuInfrastructureMock::new(Arc::clone(&calls), 0).limited(limits.clone()), None);
    let file = TargetFileManifestMock::read();
    let mut model = target_model_fixture::load(&mut gpu, &file, 1, CONTEXT);
    model.set_half_experts(half_experts);
    model.set_half_dense(half_dense);
    let clock = target_model_fixture::clock();
    let rows = [(0, 1); MAX_ROWS];
    let (mut kernels, mut dispatches) = (Vec::new(), 0);
    let cycles = (1..=MAX_ROWS).map(|n| (n, false, Heads::Last)).chain((1..=VERIFY_ROWS).map(|n| (n, true, Heads::Every)));
    for (n, verify, heads) in cycles {
        if model.settled(&gpu).history(0).len() + n > CONTEXT {
            model.reset(&mut gpu, 0).unwrap();
        }
        model.cycle(&mut gpu, &clock, &rows[..n], verify, heads).unwrap();
        if verify {
            model.commit(&mut gpu, &[(0, n)]).unwrap();
        }
        dispatches += check(&calls, &limits, &mut kernels, n);
    }
    assert!(dispatches > 0);
}
