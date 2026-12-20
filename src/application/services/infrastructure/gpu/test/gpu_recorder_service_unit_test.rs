use crate::application::services::infrastructure::files::test::files_mock::FileWriterCall;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterCalls;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterMock;
use crate::application::services::infrastructure::gpu::gpu_error_code::GPU_RECORD_FAILED;
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::ARGMAX;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::launch;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::service;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::kernel::label_types::Label;

fn line(text: &str) -> FileWriterCall {
    FileWriterCall::Line(String::from(text))
}

#[test]
fn a_recorded_command_buffer_writes_v1s_lines_and_flushes_after_all_but_dispatches() {
    let lines = FileWriterCalls::default();
    let (mut gpu, _calls) = service(1024, Some(GpuRecorderService::new(Box::new(FileWriterMock::new(lines.clone())))));
    let (first, second) = (gpu.buffer(16).unwrap(), gpu.buffer(32).unwrap());
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    // The ids follow the first bindings: `second`, bound first, is 0.
    gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(ARGMAX), &[Bind::from(&second), Bind::new(&first, 8)], &7u32, launch())).unwrap();
    gpu.send(&mut commands).unwrap();
    gpu.dispatch(&mut commands, GpuStep::new(Label::new("attn_q", ARGMAX), &[Bind::from(&first)], &(), launch())).unwrap();
    gpu.finish(commands).unwrap();
    gpu.commands(GpuQueue::Side).unwrap();
    let expected = [
        line(r#"{"cb":0,"event":"begin","queue":"main"}"#),
        FileWriterCall::Flush,
        line(
            r#"{"barrier":false,"buffers":[[0,32,0,0],[1,16,8,1]],"bytes":"07000000","event":"dispatch","groups":[2,1,1],"kernel":"argmax","threadgroup_memory":0,"threads":[32,1,1]}"#,
        ),
        line(r#"{"cb":0,"event":"send"}"#),
        FileWriterCall::Flush,
        line(
            r#"{"barrier":false,"buffers":[[0,16,0,1]],"bytes":"","event":"dispatch","groups":[2,1,1],"kernel":"argmax","threadgroup_memory":0,"threads":[32,1,1]}"#,
        ),
        line(r#"{"cb":0,"event":"commit"}"#),
        FileWriterCall::Flush,
        line(r#"{"cb":0,"event":"wait"}"#),
        FileWriterCall::Flush,
        line(r#"{"cb":1,"event":"begin","queue":"side"}"#),
        FileWriterCall::Flush,
    ];
    assert_eq!(*lines.lock().unwrap(), expected);
}

#[test]
fn a_buffer_identity_seen_again_with_another_length_fails_the_next_wait_once() {
    let lines = FileWriterCalls::default();
    let recorder = GpuRecorderService::new(Box::new(FileWriterMock::new(lines.clone())));
    let mut gpu = GpuService::new(GpuInfrastructureMock::new(GpuCalls::default(), 1024).reusing(5), Some(recorder));
    let first = gpu.buffer(16).unwrap();
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(ARGMAX), &[Bind::from(&first)], &(), launch())).unwrap();
    gpu.finish(commands).unwrap();
    drop(first);
    // Metal gives the freed address to the next buffer: the recorder sees identity 5 again, with 32 bytes now.
    let second = gpu.buffer(32).unwrap();
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(ARGMAX), &[Bind::from(&second)], &(), launch())).unwrap();
    let Err(error) = gpu.finish(commands) else { panic!("the wait passed") };
    assert_eq!(error.code(), GPU_RECORD_FAILED);
    assert_eq!(error.report_inline(), "the recording failed: a recorded buffer address names a buffer of another length");
    let commands = gpu.commands(GpuQueue::Main).unwrap();
    gpu.finish(commands).unwrap();
    let dispatch = |buffers: &str| {
        line(&format!(
            r#"{{"barrier":false,"buffers":[{buffers}],"bytes":"","event":"dispatch","groups":[2,1,1],"kernel":"argmax","threadgroup_memory":0,"threads":[32,1,1]}}"#
        ))
    };
    // The second buffer gets no id: its line keeps its place, and the wait that follows reports the failure.
    let dispatched = [Some(String::from("[0,16,0,0]")), Some(format!("[0,32,0,{}]", usize::MAX)), None];
    let mut expected = Vec::new();
    for (cb, buffers) in dispatched.iter().enumerate() {
        expected.extend([line(&format!(r#"{{"cb":{cb},"event":"begin","queue":"main"}}"#)), FileWriterCall::Flush]);
        expected.extend(buffers.iter().map(|buffers| dispatch(buffers)));
        expected.extend([
            line(&format!(r#"{{"cb":{cb},"event":"commit"}}"#)),
            FileWriterCall::Flush,
            line(&format!(r#"{{"cb":{cb},"event":"wait"}}"#)),
            FileWriterCall::Flush,
        ]);
    }
    assert_eq!(*lines.lock().unwrap(), expected);
}

#[test]
fn token_events_are_written_and_flushed() {
    let lines = FileWriterCalls::default();
    let mut recorder = GpuRecorderService::new(Box::new(FileWriterMock::new(lines.clone())));
    recorder.cycle(&[(0, 11), (0, 12)], &[vec![1, 2, 3]], Heads::Last, false);
    // Each run of rows of one slot gives its history length; a slot past the history, which the cycle refuses after
    // the event, gives 0.
    recorder.cycle(&[(1, 5), (0, 6), (3, 7), (3, 8)], &[vec![1, 2, 3], vec![4]], Heads::Every, true);
    recorder.cycle_end(&[12]);
    recorder.accept(0, &[12]);
    let expected = [
        line(r#"{"event":"cycle","heads":"last","slots":[{"pos":3,"slot":0,"tokens":[11,12]}],"verify":false}"#),
        FileWriterCall::Flush,
        line(
            r#"{"event":"cycle","heads":"every","slots":[{"pos":1,"slot":1,"tokens":[5]},{"pos":3,"slot":0,"tokens":[6]},{"pos":0,"slot":3,"tokens":[7,8]}],"verify":true}"#,
        ),
        FileWriterCall::Flush,
        line(r#"{"event":"cycle_end","tokens":[12]}"#),
        FileWriterCall::Flush,
        line(r#"{"event":"accept","slot":0,"tokens":[12]}"#),
        FileWriterCall::Flush,
    ];
    assert_eq!(*lines.lock().unwrap(), expected);
}
