use crate::application::services::infrastructure::files::test::files_mock::FileWriterCall;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterCalls;
use crate::application::services::infrastructure::files::test::files_mock::FileWriterMock;
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::ARGMAX;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::launch;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::service;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::kernel::label_types::Label;
use crate::domain::trace::trace_types::TraceCycle;
use crate::domain::trace::trace_types::TraceHeads;
use crate::domain::trace::trace_types::TraceSlot;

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
fn token_events_are_written_and_flushed() {
    let lines = FileWriterCalls::default();
    let mut recorder = GpuRecorderService::new(Box::new(FileWriterMock::new(lines.clone())));
    recorder.cycle(&TraceCycle::new(TraceHeads::Last, &[TraceSlot::new(0, 3, &[11, 12])], false));
    recorder.cycle_end(&[12]);
    recorder.accept(0, &[12]);
    let expected = [
        line(r#"{"event":"cycle","heads":"last","slots":[{"pos":3,"slot":0,"tokens":[11,12]}],"verify":false}"#),
        FileWriterCall::Flush,
        line(r#"{"event":"cycle_end","tokens":[12]}"#),
        FileWriterCall::Flush,
        line(r#"{"event":"accept","slot":0,"tokens":[12]}"#),
        FileWriterCall::Flush,
    ];
    assert_eq!(*lines.lock().unwrap(), expected);
}
