use rstest::rstest;

use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::label_types::Label;

/// The production kernel whose Metal name is `name`.
fn named(name: &str) -> Kernel {
    (0..Kernel::COUNT).filter_map(Kernel::from_index).find(|kernel| kernel.to_string() == name).unwrap()
}

#[rstest]
#[case::kernel_alone("", "hc_norm", "hc_norm")]
#[case::tensor_kind("attn_q", "column_q8_0_r8", "attn_q column_q8_0_r8")]
#[case::expert_part("experts gate+up", "expert_glu_grouped_h_iq2_xxs_b8", "experts gate+up expert_glu_grouped_h_iq2_xxs_b8")]
fn a_label_reads_as_v1s(#[case] part: &str, #[case] kernel: &str, #[case] expected: &str) {
    let label = Label::new(part, named(kernel));
    assert_eq!(label.to_string(), expected);
    assert_eq!(label.to_kernel().index(), named(kernel).index());
}

#[test]
fn a_kernel_label_is_the_kernel_name() {
    assert_eq!(Label::kernel(named("argmax")).to_string(), "argmax");
}
