use std::sync::Arc;

use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::{GpuBufferMock, GpuCall, GpuCalls, GpuInfrastructureMock};
use crate::domain::gpu::gpu_types::{Bind, GpuLibrary, GpuQueue, Launch};
use crate::legacy::gpu::{Commands, Gpu, Pipeline};

/// The facade over a mock whose pipelines allow 1024 threads per group, with one buffer, an open command buffer
/// (timed with `timed`) and the `argmax` pipeline; the calls made to set them up are already taken.
struct Setup {
    gpu: Gpu<GpuInfrastructureMock>,
    calls: GpuCalls,
    buffer: GpuBufferMock,
    commands: Commands<GpuInfrastructureMock>,
    pipeline: Pipeline,
}

impl Setup {
    fn new(timed: Option<usize>) -> Self {
        let calls = GpuCalls::default();
        let gpu = Gpu::new(GpuInfrastructureMock::new(Arc::clone(&calls), 1024));
        let buffer = gpu.buffer(16).unwrap();
        let commands = match timed {
            Some(capacity) => gpu.timed_commands(capacity).unwrap(),
            None => gpu.commands().unwrap(),
        };
        let pipeline = gpu.pipeline("argmax").unwrap();
        let setup = Self { gpu, calls, buffer, commands, pipeline };
        setup.taken();
        setup
    }

    /// Takes the calls recorded so far.
    fn taken(&self) -> Vec<GpuCall> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }

    /// One dispatch of `argmax` with the buffer bound at offset 0 and the parameter 7.
    fn dispatch(&mut self) {
        self.gpu.dispatch(&mut self.commands, "argmax", self.pipeline, &[Bind::from(&self.buffer)], Some(&7u32), Self::launch()).unwrap();
    }

    fn launch() -> Launch {
        Launch::linear(2, 32)
    }

    /// The call that `dispatch` makes on command buffer 0.
    fn dispatched() -> GpuCall {
        GpuCall::Dispatch(0, 0, vec![(0, 0)], vec![7, 0, 0, 0], Self::launch())
    }
}

#[test]
fn the_setup_builds_its_buffer_command_buffer_and_pipeline() {
    let calls = GpuCalls::default();
    let gpu = Gpu::new(GpuInfrastructureMock::new(Arc::clone(&calls), 1024));
    gpu.buffer(16).unwrap();
    gpu.commands().unwrap();
    assert_eq!(gpu.pipeline("argmax").unwrap().max_threads_per_group(), 1024);
    let expected =
        [GpuCall::Buffer(16), GpuCall::Open(GpuQueue::Main, None), GpuCall::Pipeline(GpuLibrary::Production, String::from("argmax")), GpuCall::MaxThreads(0)];
    assert_eq!(*calls.lock().unwrap(), expected);
}

#[test]
fn a_dispatch_after_another_waits_for_it_but_the_first_does_not() {
    let mut setup = Setup::new(None);
    setup.dispatch();
    setup.dispatch();
    assert_eq!(setup.taken(), [Setup::dispatched(), GpuCall::Barrier(0), Setup::dispatched()]);
}

#[test]
fn overlap_lets_one_dispatch_run_alongside_the_previous_ones() {
    let mut setup = Setup::new(None);
    setup.dispatch();
    setup.commands.overlap();
    setup.dispatch();
    setup.dispatch();
    assert_eq!(setup.taken(), [Setup::dispatched(), Setup::dispatched(), GpuCall::Barrier(0), Setup::dispatched()]);
}

#[test]
fn a_skipped_dispatch_leaves_its_wait_to_the_next_one_even_after_an_overlap() {
    let mut setup = Setup::new(None);
    setup.dispatch();
    setup.commands.skip();
    setup.commands.overlap();
    setup.dispatch();
    setup.commands.overlap();
    setup.commands.skip();
    setup.dispatch();
    let waited = [GpuCall::Barrier(0), Setup::dispatched()];
    assert_eq!(setup.taken(), [&[Setup::dispatched()][..], &waited, &waited].concat());
}

#[test]
fn a_skip_before_any_dispatch_adds_no_wait() {
    let mut setup = Setup::new(None);
    setup.commands.skip();
    setup.dispatch();
    assert_eq!(setup.taken(), [Setup::dispatched()]);
}

#[test]
fn send_splits_the_command_buffer_and_forgets_the_waits() {
    let mut setup = Setup::new(None);
    setup.dispatch();
    setup.commands.skip();
    setup.gpu.send(&mut setup.commands).unwrap();
    setup.dispatch();
    let Setup { gpu, commands, .. } = setup;
    assert_eq!(gpu.finish(commands).unwrap().dispatches(), None);
    assert_eq!(*setup.calls.lock().unwrap(), [Setup::dispatched(), GpuCall::Split(0), Setup::dispatched(), GpuCall::Submit(0), GpuCall::Wait(0)]);
}

#[test]
fn a_timed_command_buffer_names_each_pass_and_never_splits() {
    let calls = GpuCalls::default();
    let gpu = Gpu::new(GpuInfrastructureMock::new(Arc::clone(&calls), 1024));
    gpu.timed_commands(4).unwrap();
    let opened = std::mem::take(&mut *calls.lock().unwrap());
    assert_eq!(opened[..2], [GpuCall::SampleTimestamps, GpuCall::SampleTimestamps]);
    assert!(matches!(opened[2..], [GpuCall::Open(GpuQueue::Main, Some(timer))] if timer.capacity() == 4));
    let mut setup = Setup::new(Some(4));
    setup.dispatch();
    setup.gpu.send(&mut setup.commands).unwrap();
    setup.dispatch();
    let named = GpuCall::NextPass(0, String::from("argmax"));
    assert_eq!(setup.taken(), [named.clone(), Setup::dispatched(), named, GpuCall::Barrier(0), Setup::dispatched()]);
    assert_eq!(setup.gpu.finish(setup.commands).unwrap().dispatches(), Some(&[][..]));
}

#[test]
fn a_pipeline_is_built_once_from_its_library() {
    let setup = Setup::new(None);
    setup.gpu.pipeline("argmax").unwrap();
    setup.gpu.lab_pipeline("lab_noop").unwrap();
    setup.gpu.lab_pipeline("lab_noop").unwrap();
    assert_eq!(setup.taken(), [GpuCall::Pipeline(GpuLibrary::Lab, String::from("lab_noop")), GpuCall::MaxThreads(1)]);
}

#[test]
fn an_unknown_kernel_is_refused_before_the_gpu() {
    let setup = Setup::new(None);
    assert_eq!(setup.gpu.pipeline("lab_noop").err().map(|error| format!("{error:#}")).as_deref(), Some("no kernel named lab_noop"));
    assert_eq!(setup.gpu.lab_pipeline("argmax").err().map(|error| format!("{error:#}")).as_deref(), Some("no kernel named argmax"));
    assert_eq!(setup.taken(), []);
}

#[test]
fn views_hold_whole_values_of_the_buffer() {
    let setup = Setup::new(None);
    let mut buffer = setup.gpu.buffer_from(&[1u32, 2, 3]).unwrap();
    assert_eq!(setup.gpu.view::<u32>(&buffer), [1, 2, 3]);
    setup.gpu.view_mut::<u16>(&mut buffer)[1] = 9;
    assert_eq!(setup.gpu.view::<u32>(&buffer), [9 << 16 | 1, 2, 3]);
    let odd = setup.gpu.buffer(10).unwrap();
    assert_eq!(setup.gpu.view::<f32>(&odd).len(), 2);
    assert_eq!(setup.gpu.len_bytes(&odd), 10);
}
