//! Hyperparameters of a `qwen4exp` GGUF.

use anyhow::{Context, Result, ensure};

use crate::domain::model::model_gguf_types::GgufValue;
use crate::legacy::model::target_file::Gguf;

#[derive(Clone, Debug)]
pub struct Config {
    /// Trunk layers, without the MTP block.
    pub layers: usize,
    pub embd: usize,
    pub vocab: usize,
    pub eps: f32,
    /// Hyper-connection streams and the rank of their mixers.
    pub streams: usize,
    pub hc_rank: usize,
    /// Gated DeltaNet layers (`true`) and QSA layers (`false`).
    pub recurrent: Vec<bool>,
    pub gdn: Gdn,
    pub attn: Attention,
    pub moe: Moe,
    pub ple: Ple,
}

#[derive(Clone, Debug)]
pub struct Gdn {
    pub conv_kernel: usize,
    /// Head size of keys and values.
    pub head: usize,
    pub key_heads: usize,
    pub value_heads: usize,
}

impl Gdn {
    pub fn key_dim(&self) -> usize {
        self.head * self.key_heads
    }

    pub fn value_dim(&self) -> usize {
        self.head * self.value_heads
    }

    /// Channels of the short convolution: q, k and v.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

#[derive(Clone, Debug)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub rope_dims: usize,
    pub rope_base: f64,
    pub indexer_heads: usize,
    pub indexer_head: usize,
    /// Tokens the QSA indexer keeps; a context within it is attended densely.
    pub indexer_top_k: usize,
    /// Tokens per block of the QSA indexer (`attention.compress_ratios`).
    pub pool: usize,
}

#[derive(Clone, Debug)]
pub struct Moe {
    pub experts: usize,
    pub used: usize,
    pub ffn: usize,
    pub shared_ffn: usize,
}

#[derive(Clone, Debug)]
pub struct Ple {
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub head: usize,
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
}

impl Ple {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }
}

impl Config {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let arch = gguf.meta_str("general.architecture")?;
        ensure!(arch == "qwen4exp", "unsupported architecture {arch}");
        let k = |key: &str| format!("qwen4exp.{key}");
        let int = |key: &str| -> Result<usize> { Ok(gguf.meta_u64(&k(key))? as usize) };
        let all = int("block_count")?;
        let layers = all - int("nextn_predict_layers")?;
        let recurrent: Vec<bool> = gguf
            .meta(&k("attention.recurrent_layers"))
            .and_then(GgufValue::as_array)
            .context("missing recurrent_layers")?
            .iter()
            .take(layers)
            .map(|v| matches!(v, GgufValue::Bool(true)))
            .collect();
        ensure!(recurrent.len() == layers, "one layer kind per layer");
        let ratios = gguf.meta_u64_array(&k("attention.compress_ratios"))?;
        let pool = ratios.iter().copied().find(|&r| r > 0).unwrap_or(0) as usize;
        let ple_layers = gguf.meta_u64_array(&k("ple.layers"))?;
        ensure!(ple_layers.len() == 1, "one PLE layer");
        let vocab = gguf.tensor("token_embd.weight")?.rows();
        let config = Self {
            layers,
            embd: int("embedding_length")?,
            vocab,
            eps: gguf.meta_f64(&k("attention.layer_norm_rms_epsilon"))? as f32,
            streams: int("hyper_connection.count")?,
            hc_rank: int("hyper_connection.low_rank")?,
            recurrent,
            gdn: Gdn {
                conv_kernel: int("ssm.conv_kernel")?,
                head: int("ssm.state_size")?,
                key_heads: int("ssm.group_count")?,
                value_heads: int("ssm.time_step_rank")?,
            },
            attn: Attention {
                heads: int("attention.head_count")?,
                kv_heads: int("attention.head_count_kv")?,
                head: int("attention.key_length")?,
                rope_dims: int("rope.dimension_count")?,
                rope_base: gguf.meta_f64(&k("rope.freq_base"))?,
                indexer_heads: int("attention.indexer.head_count")?,
                indexer_head: int("attention.indexer.key_length")?,
                indexer_top_k: int("attention.indexer.top_k")?,
                pool,
            },
            moe: Moe {
                experts: int("expert_count")?,
                used: int("expert_used_count")?,
                ffn: int("expert_feed_forward_length")?,
                shared_ffn: int("expert_shared_feed_forward_length")?,
            },
            ple: Ple {
                layer: ple_layers[0] as usize,
                ngram: int("ple.ngram_size")?,
                heads_per_ngram: int("ple.heads_per_ngram")?,
                conv_kernel: int("ple.conv_kernel")?,
                head: int("embedding_length_per_layer_input")?,
                eos: int("ple.eos_token_id")? as u32,
                multipliers: gguf.meta_u64_array(&k("ple.layer_multipliers"))?,
                offsets: gguf.meta_u64_array(&k("ple.head_offsets"))?,
                vocab_sizes: gguf.meta_u64_array(&k("ple.head_vocab_sizes"))?,
            },
        };
        ensure!(config.ple.multipliers.len() >= config.ple.ngram, "one PLE multiplier per n-gram position");
        ensure!(config.ple.offsets.len() >= config.ple.heads(), "one PLE offset per head");
        ensure!(config.ple.heads() * config.ple.head == config.embd, "the PLE heads fill the embedding");
        ensure!(config.gdn.value_heads.is_multiple_of(config.gdn.key_heads), "value heads group key heads");
        ensure!(config.attn.heads.is_multiple_of(config.attn.kv_heads), "query heads group key heads");
        Ok(config)
    }
}
