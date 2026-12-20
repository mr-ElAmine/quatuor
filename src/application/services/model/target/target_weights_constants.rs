//! The tensor parts of V1's engine, in one list: the text between `blk.{N}.` and `.weight` of the block tensors that it
//! names (`blk.{N}.{part}` for `ssm_dt.bias` and `ssm_a`), and before `.weight` for the head's. A matrix's part is also
//! the label of its dispatches in the profile and the skip filter, as V1's `kind(name)` gave it.

/// The hyper-connection mixer before the attention or GDN block: its norm vector, inject (down) and up matrices.
pub const HC_ATTN_NORM: &str = "hc_attn_norm";
pub const HC_ATTN_DOWN: &str = "hc_attn_down_inject";
pub const HC_ATTN_UP: &str = "hc_attn_up";

/// The hyper-connection mixer before the feed-forward block.
pub const HC_FFN_NORM: &str = "hc_ffn_norm";
pub const HC_FFN_DOWN: &str = "hc_ffn_down_inject";
pub const HC_FFN_UP: &str = "hc_ffn_up";

/// A GDN block: two input projections, the convolution, the two vectors V1 names without `.weight`, the gate norm and
/// the output projection.
pub const ATTN_QKV_GATE: &str = "attn_qkv_gate";
pub const SSM_BETA_ALPHA: &str = "ssm_beta_alpha";
pub const SSM_CONV1D: &str = "ssm_conv1d";
pub const SSM_DT_BIAS: &str = "ssm_dt.bias";
pub const SSM_A: &str = "ssm_a";
pub const SSM_NORM: &str = "ssm_norm";
pub const SSM_OUT: &str = "ssm_out";

/// A QSA block: the projections, the head norms and the output projection.
pub const ATTN_Q: &str = "attn_q";
pub const ATTN_K: &str = "attn_k";
pub const ATTN_V: &str = "attn_v";
pub const ATTN_Q_NORM: &str = "attn_q_norm";
pub const ATTN_K_NORM: &str = "attn_k_norm";
pub const ATTN_OUTPUT: &str = "attn_output";

/// The indexer of a QSA block, which V1 looks up only when it runs.
pub const INDEXER_Q_PROJ: &str = "indexer.q_proj";
pub const INDEXER_K_PROJ: &str = "indexer.k_proj";
pub const INDEXER_Q_NORM: &str = "indexer.q_norm";
pub const INDEXER_K_NORM: &str = "indexer.k_norm";

/// The feed-forward block: the router, the shared expert and the stacked experts.
pub const FFN_GATE_INP: &str = "ffn_gate_inp";
pub const FFN_GATE_SHEXP: &str = "ffn_gate_shexp";
pub const FFN_UP_SHEXP: &str = "ffn_up_shexp";
pub const FFN_GATE_INP_SHEXP: &str = "ffn_gate_inp_shexp";
pub const FFN_GATE_EXPS: &str = "ffn_gate_exps";
pub const FFN_UP_EXPS: &str = "ffn_up_exps";
pub const FFN_DOWN_EXPS: &str = "ffn_down_exps";
pub const FFN_DOWN_SHEXP: &str = "ffn_down_shexp";

/// The per-layer embeddings of the PLE layer.
pub const PLE_KEY: &str = "ple_key";
pub const PLE_VALUE: &str = "ple_value";
pub const PLE_NORM_KEY: &str = "ple_norm_key";
pub const PLE_NORM_QUERY: &str = "ple_norm_query";
pub const PLE_NORM_CONV: &str = "ple_norm_conv";
pub const PLE_CONV1D: &str = "ple_conv1d";

/// The head, outside the blocks: its hyper-connection mixer and the LM head.
pub const OUTPUT_HC_NORM: &str = "output_hc_norm";
pub const OUTPUT_HC_DOWN: &str = "output_hc_down";
pub const OUTPUT_HC_UP: &str = "output_hc_up";
pub const OUTPUT: &str = "output";
