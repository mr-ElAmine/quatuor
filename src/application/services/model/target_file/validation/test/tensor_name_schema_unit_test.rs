use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;

#[test]
fn the_three_forms_render_v1s_names() {
    assert_eq!(TensorName::render(0, "attn_qkv_gate"), "blk.0.attn_qkv_gate.weight");
    assert_eq!(TensorName::render(39, "indexer.q_proj"), "blk.39.indexer.q_proj.weight");
    assert_eq!(TensorName::render_tail(2, "ssm_dt.bias"), "blk.2.ssm_dt.bias");
    assert_eq!(TensorName::render_top("output_hc_norm"), "output_hc_norm.weight");
}

#[test]
fn the_parts_give_v1s_block_number_and_the_part() {
    let parts = |name| TensorName::new(name).parts();
    assert_eq!(parts("blk.12.ffn_up_exps.weight"), (Some(12), "ffn_up_exps"));
    assert_eq!(parts("blk.3.ssm_a"), (Some(3), "ssm_a"));
    assert_eq!(parts("blk.3.ssm_dt.bias"), (Some(3), "ssm_dt.bias"));
    assert_eq!(parts("blk.40.nextn.eh_proj.weight"), (Some(40), "nextn.eh_proj"));
    assert_eq!(parts("blk.05.attn_q.weight"), (Some(5), "attn_q"));
    assert_eq!(parts("token_embd.weight"), (None, "token_embd"));
    assert_eq!(parts("blk.x.attn_norm.weight"), (None, "blk.x.attn_norm"));
    assert_eq!(parts("rope_freqs"), (None, "rope_freqs"));
}

#[test]
fn every_name_of_the_target_manifest_renders_back_from_its_parts() {
    let names = TargetFileManifestMock::names();
    assert_eq!(names.len(), 912);
    for name in &names {
        let forms = match TensorName::new(name).parts() {
            (Some(block), part) => vec![TensorName::render(block, part), TensorName::render_tail(block, part)],
            (None, part) => vec![TensorName::render_top(part)],
        };
        assert_eq!(forms.iter().filter(|form| *form == name).count(), 1, "{name} renders back from its parts in exactly one form");
    }
    let blocks: Vec<usize> = names.iter().filter_map(|name| TensorName::new(name).parts().0).collect();
    assert_eq!((blocks.iter().min(), blocks.iter().max(), blocks.len()), (Some(&0), Some(&40), 906));
}

#[test]
fn the_engine_loads_the_trunk_blocks_and_the_head_by_block_number() {
    let wanted = |name: &str| TensorName::new(name).is_wanted(40);
    assert!(wanted("blk.0.attn_norm.weight") && wanted("blk.39.ffn_down_exps.weight") && wanted("blk.39.ssm_a"));
    assert!(wanted("output.weight") && wanted("output_norm.weight"));
    assert!(!wanted("blk.40.nextn.eh_proj.weight") && !wanted("blk.x.attn_norm.weight"));
    assert!(!wanted("token_embd.weight") && !wanted("per_layer_token_embd.weight") && !wanted("rope_freqs.weight"));
    // The number is compared, as V1 did, not its text: block 05 is block 5.
    assert!(wanted("blk.05.attn_norm.weight"));
}
