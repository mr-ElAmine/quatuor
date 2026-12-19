use rstest::rstest;

use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::ARGMAX;
use crate::domain::kernel::label_types::Label;

#[rstest]
#[case::part_of_the_tensor_kind(&["attn"], "attn_q", true)]
#[case::part_of_the_kernel(&["argm"], "", true)]
#[case::across_part_and_kernel(&["gate+up arg"], "experts gate+up", true)]
#[case::any_of_the_patterns(&["ssm", "q argmax"], "attn_q", true)]
#[case::no_pattern_inside(&["ssm"], "attn_q", false)]
#[case::no_pattern(&[], "attn_q", false)]
fn a_dispatch_is_left_out_when_its_label_contains_a_pattern(#[case] patterns: &[&str], #[case] part: &str, #[case] skipped: bool) {
    let mut skip = GpuSkipService::new(patterns.iter().map(|pattern| String::from(*pattern)).collect());
    assert_eq!(skip.skips(Label::new(part, ARGMAX)), skipped);
}

#[test]
fn each_label_is_matched_on_its_own_text() {
    let mut skip = GpuSkipService::new(vec![String::from("attn_q argmax")]);
    assert!(skip.skips(Label::new("attn_q", ARGMAX)));
    assert!(!skip.skips(Label::kernel(ARGMAX)));
}
