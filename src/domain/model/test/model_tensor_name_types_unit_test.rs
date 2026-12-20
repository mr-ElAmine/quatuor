use crate::domain::model::model_tensor_name_types::TensorName;

#[test]
fn the_engine_loads_the_trunk_blocks_and_the_head() {
    let wanted = |name: &str| TensorName::new(name).is_wanted(40);
    assert!(wanted("blk.0.attn_norm.weight") && wanted("blk.39.ffn_down_exps.weight"));
    assert!(wanted("output.weight") && wanted("output_norm.weight"));
    assert!(!wanted("blk.40.nextn.eh_proj.weight") && !wanted("blk.x.attn_norm.weight"));
    assert!(!wanted("token_embd.weight") && !wanted("per_layer_token_embd.weight") && !wanted("rope_freqs.weight"));
}
