use std::sync::Arc;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterCall;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterCalls;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterMock;
use crate::application::services::infrastructure::gpu::gpu_error_code::GPU_THREADS_EXCEEDED;
use crate::application::services::infrastructure::gpu::gpu_profile_service::GpuProfileService;
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuBufferMock;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::PASS_SECONDS;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::ARGMAX;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::launch;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::service;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::taken;
use crate::domain::clock::clock_types::Instant;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::domain::kernel::lab_kernel_types::MachineKernel;
use crate::domain::kernel::label_types::Label;

/// A service over a mock whose pipelines allow 1024 threads per group, with one buffer, an open command buffer of the
/// main queue and the `argmax` pipeline; the calls made to set them up are already taken.
struct Setup {
    gpu: GpuService<GpuInfrastructureMock>,
    calls: GpuCalls,
    buffer: GpuBufferMock,
    commands: GpuCommands<GpuInfrastructureMock>,
}

impl Setup {
    fn new() -> Self {
        let (mut gpu, calls) = service(1024, None);
        let buffer = gpu.buffer(16).unwrap();
        let commands = gpu.commands(GpuQueue::Main).unwrap();
        gpu.max_threads(ARGMAX).unwrap();
        taken(&calls);
        Self { gpu, calls, buffer, commands }
    }

    /// One dispatch of `argmax` under `label`, with the buffer bound at offset 0 and the parameter 7.
    fn dispatch_as(&mut self, label: Label<'_>) {
        self.gpu.dispatch(&mut self.commands, GpuStep::new(label, &[Bind::from(&self.buffer)], &7u32, launch())).unwrap();
    }

    fn dispatch(&mut self) {
        self.dispatch_as(Label::kernel(ARGMAX));
    }

    fn taken(&self) -> Vec<GpuCall> {
        taken(&self.calls)
    }

    /// The call that `dispatch` makes on command buffer 0.
    fn dispatched() -> GpuCall {
        GpuCall::Dispatch(0, 0, vec![(0, 0)], vec![7, 0, 0, 0], launch())
    }

    /// The calls of three dispatches, the last two of which wait.
    fn waited_twice() -> Vec<GpuCall> {
        let waited = [GpuCall::Barrier(0), Self::dispatched()];
        [&[Self::dispatched()][..], &waited, &waited].concat()
    }
}

/// A profile whose clock reads 0.05 s around the 50 ms sleep of the tick measure, so its tick is 0.05 s: the mock's
/// timestamps do not move, and the measure divides by one tick at least.
fn profile(capacity: usize) -> GpuProfileService {
    let mut clock = MockClockService::new();
    clock.expect_now().times(1).return_const(Instant::new(1.0));
    clock.expect_sleep().times(1).return_const(());
    clock.expect_seconds_since().times(1).return_const(0.05);
    GpuProfileService::new(Arc::new(clock), capacity)
}

#[test]
fn the_setup_builds_its_buffer_command_buffer_and_pipeline() {
    let (mut gpu, calls) = service(1024, None);
    gpu.buffer(16).unwrap();
    gpu.commands(GpuQueue::Main).unwrap();
    assert_eq!(gpu.max_threads(ARGMAX).unwrap(), 1024);
    let expected =
        [GpuCall::Buffer(16), GpuCall::Open(GpuQueue::Main, None), GpuCall::Pipeline(GpuLibrary::Production, String::from("argmax")), GpuCall::MaxThreads(0)];
    assert_eq!(taken(&calls), expected);
}

#[test]
fn a_dispatch_after_another_waits_for_it_but_the_first_does_not() {
    let mut setup = Setup::new();
    setup.dispatch();
    setup.dispatch();
    assert_eq!(setup.taken(), [Setup::dispatched(), GpuCall::Barrier(0), Setup::dispatched()]);
}

#[test]
fn overlap_lets_one_dispatch_run_alongside_the_previous_ones() {
    let mut setup = Setup::new();
    setup.dispatch();
    setup.commands.overlap();
    setup.dispatch();
    setup.dispatch();
    assert_eq!(setup.taken(), [Setup::dispatched(), Setup::dispatched(), GpuCall::Barrier(0), Setup::dispatched()]);
}

#[test]
fn a_skipped_dispatch_leaves_its_wait_to_the_next_one_even_after_an_overlap() {
    let mut setup = Setup::new();
    setup.dispatch();
    setup.commands.skip();
    setup.commands.overlap();
    setup.dispatch();
    setup.commands.overlap();
    setup.commands.skip();
    setup.dispatch();
    assert_eq!(setup.taken(), Setup::waited_twice());
}

#[test]
fn a_skip_before_any_dispatch_adds_no_wait() {
    let mut setup = Setup::new();
    setup.commands.skip();
    setup.dispatch();
    assert_eq!(setup.taken(), [Setup::dispatched()]);
}

#[test]
fn the_skip_filter_leaves_out_the_labels_it_names_and_their_waits_go_to_the_next_dispatch() {
    let mut setup = Setup::new();
    setup.gpu.skip(Some(GpuSkipService::new(vec![String::from("attn")])));
    setup.dispatch();
    setup.commands.overlap();
    setup.dispatch_as(Label::new("attn_q", ARGMAX));
    setup.dispatch();
    setup.gpu.skip(None);
    setup.dispatch_as(Label::new("attn_q", ARGMAX));
    assert_eq!(setup.taken(), Setup::waited_twice());
}

#[test]
fn a_skipped_dispatch_builds_no_pipeline_and_writes_no_recording_line() {
    let lines = FileWriterCalls::default();
    let (mut gpu, calls) = service(1024, Some(GpuRecorderService::new(Box::new(FileWriterMock::new(lines.clone())))));
    gpu.skip(Some(GpuSkipService::new(vec![String::from("argmax")])));
    let buffer = gpu.buffer(16).unwrap();
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    taken(&calls);
    gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(ARGMAX), &[Bind::from(&buffer)], &7u32, launch())).unwrap();
    assert_eq!(taken(&calls), []);
    // The command buffer's `begin` line only: no `dispatch` line.
    let begin = FileWriterCall::Line(String::from(r#"{"cb":0,"event":"begin","queue":"main"}"#));
    assert_eq!(*lines.lock().unwrap(), [begin, FileWriterCall::Flush]);
}

#[test]
fn send_splits_the_command_buffer_and_forgets_the_waits() {
    let mut setup = Setup::new();
    setup.dispatch();
    setup.commands.skip();
    setup.gpu.send(&mut setup.commands).unwrap();
    setup.dispatch();
    let Setup { mut gpu, commands, calls, .. } = setup;
    let (_settled, timing) = gpu.finish(commands).unwrap();
    assert_eq!(timing.dispatches(), None);
    assert_eq!(taken(&calls), [Setup::dispatched(), GpuCall::Split(0), Setup::dispatched(), GpuCall::Submit(0), GpuCall::Wait(0)]);
}

#[test]
fn a_timed_command_buffer_names_each_pass_never_splits_and_pairs_its_times_with_its_labels() {
    let (mut gpu, calls) = service(1024, None);
    assert!(gpu.profile(Some(profile(4))).is_none());
    assert!(gpu.profiling());
    let buffer = gpu.buffer(16).unwrap();
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    let opened = [GpuCall::Buffer(16), GpuCall::SampleTimestamps, GpuCall::SampleTimestamps, GpuCall::Open(GpuQueue::Main, Some(GpuTimer::new(4, 0.05)))];
    assert_eq!(taken(&calls), opened);
    let binds = [Bind::from(&buffer)];
    gpu.dispatch(&mut commands, GpuStep::new(Label::new("attn_q", ARGMAX), &binds, &7u32, launch())).unwrap();
    gpu.send(&mut commands).unwrap();
    gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(ARGMAX), &binds, &7u32, launch())).unwrap();
    let built = [GpuCall::Pipeline(GpuLibrary::Production, String::from("argmax")), GpuCall::MaxThreads(0)];
    let first = [GpuCall::NextPass(0, String::from("attn_q argmax")), Setup::dispatched()];
    let second = [GpuCall::NextPass(0, String::from("argmax")), GpuCall::Barrier(0), Setup::dispatched()];
    assert_eq!(taken(&calls), [&built[..], &first, &second].concat());
    let (_settled, timing) = gpu.finish(commands).unwrap();
    let paired = [(String::from("attn_q argmax"), PASS_SECONDS), (String::from("argmax"), PASS_SECONDS)];
    assert_eq!(timing.dispatches(), Some(&paired[..]));
    // The tick is measured once per profile: a second timed command buffer samples no timestamps.
    gpu.commands(GpuQueue::Main).unwrap();
    assert_eq!(taken(&calls)[2..], [GpuCall::Open(GpuQueue::Main, Some(GpuTimer::new(4, 0.05)))]);
    let totals = gpu.profile(None).unwrap().totals();
    assert_eq!(totals.into_iter().collect::<Vec<_>>(), [(String::from("argmax"), (1, PASS_SECONDS)), (String::from("attn_q argmax"), (1, PASS_SECONDS))]);
    assert!(!gpu.profiling());
}

#[test]
fn the_side_queue_is_never_timed() {
    let (mut gpu, calls) = service(1024, None);
    gpu.profile(Some(GpuProfileService::new(Arc::new(MockClockService::new()), 4)));
    gpu.commands(GpuQueue::Side).unwrap();
    assert_eq!(taken(&calls), [GpuCall::Open(GpuQueue::Side, None)]);
}

#[test]
fn a_pipeline_is_built_once_from_its_library() {
    let mut setup = Setup::new();
    setup.dispatch();
    setup.gpu.max_threads(ARGMAX).unwrap();
    let noop = LabKernel::Machine(MachineKernel::Noop);
    for _ in 0..2 {
        setup.gpu.dispatch_lab(&mut setup.commands, noop, &[], &(), Launch::linear(1, 1)).unwrap();
    }
    let lab = GpuCall::Dispatch(0, 1, Vec::new(), Vec::new(), Launch::linear(1, 1));
    let built = [GpuCall::Pipeline(GpuLibrary::Lab, String::from("lab_noop")), GpuCall::MaxThreads(1)];
    assert_eq!(setup.taken(), [&[Setup::dispatched()][..], &built, &[GpuCall::Barrier(0), lab.clone(), GpuCall::Barrier(0), lab]].concat());
}

#[test]
fn every_kernel_name_reaches_the_adapter_whole() {
    let (mut gpu, calls) = service(1024, None);
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    let mut expected = Vec::new();
    for kernel in (0..Kernel::COUNT).filter_map(Kernel::from_index) {
        gpu.max_threads(kernel).unwrap();
        expected.push(GpuCall::Pipeline(GpuLibrary::Production, kernel.to_string()));
    }
    for kernel in (0..LabKernel::COUNT).filter_map(LabKernel::from_index) {
        gpu.dispatch_lab(&mut commands, kernel, &[], &(), Launch::linear(1, 1)).unwrap();
        expected.push(GpuCall::Pipeline(GpuLibrary::Lab, kernel.to_string()));
    }
    let named: Vec<GpuCall> = taken(&calls).into_iter().filter(|call| matches!(call, GpuCall::Pipeline(..))).collect();
    assert_eq!(named, expected);
}

#[test]
fn a_launch_over_the_thread_limit_is_refused_before_the_dispatch() {
    let (mut gpu, calls) = service(16, None);
    let buffer = gpu.buffer(16).unwrap();
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    taken(&calls);
    let error = gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(ARGMAX), &[Bind::from(&buffer)], &7u32, launch())).unwrap_err();
    assert_eq!(error.code(), GPU_THREADS_EXCEEDED);
    assert_eq!(error.report_inline(), "argmax: 32 threads per group, at most 16");
    assert_eq!(taken(&calls), [GpuCall::Pipeline(GpuLibrary::Production, String::from("argmax")), GpuCall::MaxThreads(0)]);
}

#[test]
fn zero_sized_params_bind_no_bytes() {
    let mut setup = Setup::new();
    setup.gpu.dispatch(&mut setup.commands, GpuStep::new(Label::kernel(ARGMAX), &[Bind::from(&setup.buffer)], &(), launch())).unwrap();
    assert_eq!(setup.taken(), [GpuCall::Dispatch(0, 0, vec![(0, 0)], Vec::new(), launch())]);
}

#[test]
fn settle_waits_for_the_pending_commands_only() {
    let mut setup = Setup::new();
    setup.gpu.settle(None).unwrap();
    assert_eq!(setup.taken(), []);
    let Setup { mut gpu, commands, calls, .. } = setup;
    let pending = gpu.commit(commands);
    gpu.settle(Some(pending)).unwrap();
    assert_eq!(taken(&calls), [GpuCall::Submit(0), GpuCall::Wait(0)]);
}

#[test]
fn views_hold_whole_values_of_the_buffer() {
    let mut setup = Setup::new();
    let settled = setup.gpu.settle(None).unwrap();
    let mut buffer = setup.gpu.buffer_from(&[1u32, 2, 3]).unwrap();
    assert_eq!(setup.gpu.read::<u32>(&buffer, &settled), [1, 2, 3]);
    setup.gpu.write::<u16>(&mut buffer, &settled)[1] = 9;
    assert_eq!(setup.gpu.read::<u32>(&buffer, &settled), [9 << 16 | 1, 2, 3]);
    let odd = setup.gpu.buffer(10).unwrap();
    assert_eq!(setup.gpu.read::<f32>(&odd, &settled).len(), 2);
    assert_eq!(setup.gpu.buffer_length(&odd), 10);
    setup.gpu.floats(3).unwrap();
    assert_eq!(setup.taken(), [GpuCall::Buffer(12), GpuCall::Buffer(10), GpuCall::Buffer(12)]);
}

#[test]
fn device_asks_the_adapter() {
    let setup = Setup::new();
    assert_eq!(setup.gpu.device().name(), "mock");
    assert_eq!(setup.taken(), [GpuCall::Device]);
}
