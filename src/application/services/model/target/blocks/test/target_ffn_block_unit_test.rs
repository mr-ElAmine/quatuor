use std::sync::Arc;

use rstest::rstest;

use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::infrastructure::parallel::test::parallel_fixture;
use crate::application::services::model::target::target_error_code::TARGET_KERNEL_MISSING;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::gpu::gpu_types::GpuQueue;

/// The GGML type ids of two formats that the manifest's experts do not use: a block format and an iq format.
const Q4_K: u32 = 12;
const IQ2_XXS: u32 = 16;

/// The routed experts of layer 0.
const EXPERTS: [&str; 3] = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
/// The down matrix of the routed experts of layer 0.
const EXPERTS_DOWN: [&str; 1] = ["blk.0.ffn_down_exps.weight"];
/// The gate and up matrices of the shared expert of layer 0.
const SHARED: [&str; 2] = ["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight"];

/// The failure of the ffn block of layer 0 on `n` rows, with the half expert kernels, over the manifest's target whose
/// tensors named in `retyped` are in the GGML type `type_id`: its code and its block report. The target loads on
/// `GpuInfrastructureMock`; the weights service runs its jobs in order, which the manifest's repack leaves alone.
fn ffn_failure(retyped: &[&str], type_id: u32, n: usize) -> Option<(ErrorCode, String)> {
    let target = TargetFileManifestMock::retyped(|name, id| if retyped.contains(&name) { type_id } else { id });
    let (mut gpu, _calls) = gpu_service_fixture::service(1024, None);
    let weights = WeightsService::new(Arc::new(parallel_fixture::in_order()));
    let mut model = TargetLoaderService::new(&weights).load(&mut gpu, &target, 1, 256, Vec::new(), Vec::new(), &mut |_| ()).unwrap();
    model.half_experts = true;
    let mut cmd = gpu.commands(GpuQueue::Main).unwrap();
    model.ffn(&mut gpu, &mut cmd, 0, model.weights.layer(0).ffn(), n).err().map(|error| (error.code(), error.report_block()))
}

/// V1's failure on the kernel named `name`, which the library does not hold.
fn missing(name: &str) -> (ErrorCode, String) {
    (TARGET_KERNEL_MISSING, format!("Error: no kernel named {name}"))
}

#[rstest]
#[case::ungrouped_glu(&EXPERTS, 1, "expert_glu_h_q4_k")]
#[case::grouped_glu(&EXPERTS, 8, "expert_glu_grouped_h_q4_k")]
#[case::wide_grouped_glu(&EXPERTS, 96, "expert_glu_grouped_h_q4_k_b8")]
#[case::ungrouped_down(&EXPERTS_DOWN, 1, "expert_down_h_q4_k")]
#[case::grouped_down_after_the_stage_tiles(&EXPERTS_DOWN, 8, "expert_down_grouped_h_q4_k")]
fn a_half_expert_kernel_of_a_format_that_is_not_an_iq_format_fails_with_v1_s_text(#[case] retyped: &[&str], #[case] n: usize, #[case] name: &str) {
    assert_eq!(ffn_failure(retyped, Q4_K, n), Some(missing(name)));
}

#[test]
fn the_glu_kernel_of_the_shared_expert_runs_up_to_8_rows_and_fails_past_them_with_v1_s_text() {
    assert_eq!(ffn_failure(&SHARED, IQ2_XXS, 8), None);
    assert_eq!(ffn_failure(&SHARED, IQ2_XXS, 9), Some(missing("glu_iq2_xxs_r16")));
}
