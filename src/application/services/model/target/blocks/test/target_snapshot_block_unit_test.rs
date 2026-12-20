use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::test::target_model_fixture;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::decoding::decoding_types::SlotSnapshot;

type Target<'a> = TargetModelService<'a, GpuInfrastructureMock>;

/// Gives every value of the target's state buffers its own number, so that a copy from a wrong place shows.
fn numbered(gpu: &GpuService<GpuInfrastructureMock>, model: &mut Target<'_>) {
    let settled = &model.settled;
    for buffer in [&mut model.state.conv, &mut model.state.ple] {
        for (i, value) in gpu.write::<f32>(buffer, settled).iter_mut().enumerate() {
            *value = i as f32;
        }
    }
    for buffer in [&mut model.state.ssm, &mut model.state.keys, &mut model.state.values] {
        for (i, value) in gpu.write::<u16>(buffer, settled).iter_mut().enumerate() {
            *value = (i * 7 % 65_521) as u16;
        }
    }
}

#[test]
fn a_snapshot_restored_in_another_slot_carries_the_states_the_kv_rows_and_the_history() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 256);
    model.cycle(&mut gpu, &target_model_fixture::clock(), &[(0, 5), (0, 6), (0, 7)], false, Heads::Last).unwrap();
    numbered(&gpu, &mut model);
    let room = model.settled(&gpu).history(1).as_ptr();
    let snapshot = model.snapshot(&mut gpu, 0, true).unwrap();
    model.restore(&mut gpu, 1, &snapshot).unwrap();
    assert_eq!(snapshot.tokens(), [5, 6, 7]);
    assert_eq!(model.settled(&gpu).history(1), [5, 6, 7]);
    assert_eq!((model.history[1].as_ptr(), model.history[1].capacity()), (room, 256), "the history is refilled in its reserved room");
    let (conv, ssm, ple) = (snapshot.conv().len(), snapshot.ssm().len(), snapshot.ple().len());
    for (buffer, n) in [(&model.state.conv, conv), (&model.state.ple, ple)] {
        let values = gpu.read::<f32>(buffer, &model.settled);
        assert_eq!(values[n..2 * n], values[..n]);
    }
    let values = gpu.read::<u16>(&model.state.ssm, &model.settled);
    assert_eq!(values[ssm..2 * ssm], values[..ssm]);
    let row = model.config.attn().kv_heads() * model.config.attn().head();
    for buffer in [&model.state.keys, &model.state.values] {
        let values = gpu.read::<u16>(buffer, &model.settled);
        for layer in 0..model.qsa_layers {
            let at = |slot: usize| (slot * model.qsa_layers + layer) * model.context * row;
            assert_eq!(values[at(1)..at(1) + 3 * row], values[at(0)..at(0) + 3 * row], "layer {layer}");
        }
    }
    let kv = 2 * model.qsa_layers * 3 * row;
    assert_eq!(snapshot.bytes(), 4 * (conv + ple) + 2 * (ssm + kv));
}

#[test]
fn a_reset_zeroes_the_slot_s_states_and_empties_its_history_in_its_reserved_room() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 256);
    model.cycle(&mut gpu, &target_model_fixture::clock(), &[(1, 5), (1, 6)], false, Heads::Last).unwrap();
    numbered(&gpu, &mut model);
    let room = model.history[1].as_ptr();
    let sizes = model.snapshot(&mut gpu, 1, false).unwrap();
    model.reset(&mut gpu, 1).unwrap();
    assert_eq!(model.settled(&gpu).history(1), [0_u32; 0]);
    assert_eq!((model.history[1].as_ptr(), model.history[1].capacity()), (room, 256));
    for (buffer, n) in [(&model.state.conv, sizes.conv().len()), (&model.state.ple, sizes.ple().len())] {
        let values = gpu.read::<f32>(buffer, &model.settled);
        assert!(values[n..2 * n].iter().all(|&value| value == 0.0));
        assert_eq!(values[n - 1], (n - 1) as f32, "slot 0 is left alone");
    }
    let n = sizes.ssm().len();
    assert!(gpu.read::<u16>(&model.state.ssm, &model.settled)[n..2 * n].iter().all(|&value| value == 0));
}

/// A target of 2 slots whose last commit the GPU may still run, its calls (none taken yet), and a snapshot of slot 0
/// taken before.
fn committing(file: &TargetFileManifestMock) -> (GpuService<GpuInfrastructureMock>, GpuCalls, Target<'_>, SlotSnapshot) {
    let (mut gpu, calls, mut model) = target_model_fixture::target(file, 2, 256);
    let clock = target_model_fixture::clock();
    model.cycle(&mut gpu, &clock, &[(0, 1)], false, Heads::Last).unwrap();
    let snapshot = model.snapshot(&mut gpu, 0, true).unwrap();
    model.cycle(&mut gpu, &clock, &[(0, 2), (0, 3)], true, Heads::Every).unwrap();
    model.commit(&mut gpu, &[(0, 1)]).unwrap();
    gpu_service_fixture::taken(&calls);
    (gpu, calls, model, snapshot)
}

#[test]
fn the_views_add_no_wait_while_a_commit_runs() {
    let file = TargetFileManifestMock::read();
    let (gpu, calls, model, _) = committing(&file);
    let views = model.settled(&gpu);
    let (e, v, used) = (model.config.embd(), model.config.vocab(), model.config.moe().used());
    assert_eq!((views.hidden(1).len(), views.logits(1).len(), views.routes(0, 1).len(), views.taps(1).len()), (e, v, 2 * used, e));
    assert_eq!(views.history(0), [1, 2]);
    assert_eq!(gpu_service_fixture::taken(&calls), Vec::new(), "the views read under the proof of the last wait");
}

#[test]
fn reset_snapshot_and_restore_wait_for_a_running_commit_first() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, calls, mut model, _) = committing(&file);
    model.reset(&mut gpu, 1).unwrap();
    assert!(matches!(gpu_service_fixture::taken(&calls)[..], [GpuCall::Wait(_)]), "reset");
    let (mut gpu, calls, mut model, _) = committing(&file);
    model.snapshot(&mut gpu, 0, true).unwrap();
    assert!(matches!(gpu_service_fixture::taken(&calls)[..], [GpuCall::Wait(_)]), "snapshot");
    let (mut gpu, calls, mut model, snapshot) = committing(&file);
    model.restore(&mut gpu, 1, &snapshot).unwrap();
    assert!(matches!(gpu_service_fixture::taken(&calls)[..], [GpuCall::Wait(_)]), "restore");
}
