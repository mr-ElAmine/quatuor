//! The DFlash2 draft on the GPU (kernels/draft.metal). It reads, for each token of a
//! stream, the block inputs the target keeps for it (`Engine::captures`): `ingest` turns
//! them into its KV cache. `propose` then runs a block of 8 rows, an anchor token and 7
//! mask tokens, through its 5 layers and the target's vocabulary head, and a selector
//! walks one path through the 16 best candidates of each position.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::weights::{Source, Weights};
use super::{Engine, MAX_ROWS, VERIFY_ROWS};
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::domain::files::files_types::FilePath;
use crate::domain::gpu::gpu_types::{Bind, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::{D_BLOCK, D_EMBD, D_GROUPS, D_HEAD, D_KV, D_Q_PER_KV, D_TAPS, D_TOP, DraftRow, DraftStep, Step};
use crate::domain::model::model_tensor_file_types::{TensorFile, TensorFileTensor};
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::formats::quant::{GgmlType, dequantize, quantize_q8_0};
use crate::legacy::legacy_shim::LegacyResult;

/// The name of the draft's vocabulary head among its weights.
const HEAD: &str = "head.weight";

/// The tokens a draft proposes after an anchor, and its probability of each (its own
/// softmax, before the selector's transitions).
#[derive(Clone, Copy, Debug, Default)]
pub struct Proposal {
    pub tokens: [u32; D_BLOCK - 1],
    pub probabilities: [f32; D_BLOCK - 1],
}

/// The threshold of `Proposal::budget` for a verify cycle of `streams` streams. Below 8, the
/// cycle reads its weights for few rows and one more row costs little; from 8, each row costs
/// its share of the computation. On the bench, against one threshold for all: at 1 stream 0.6
/// makes 9 % more tokens per second than 0.7; at 16 streams 0.7 makes 1.3 % (pages of the PLE
/// table in memory) to 2.8 % (read from the disk) more than 0.6, 0.8 and 0.9 no more; at 4 and
/// 8 streams 0.6 and 0.7 are equal.
pub fn default_threshold(streams: usize) -> f32 {
    if streams < 8 { 0.6 } else { 0.7 }
}

impl Proposal {
    /// How many leading tokens to verify: while the product of their probabilities stays
    /// at least `threshold` (all of them for a threshold of 0).
    pub fn budget(&self, threshold: f32) -> usize {
        let mut product = 1.0;
        self.probabilities
            .iter()
            .take_while(|&&p| {
                product *= p;
                product >= threshold
            })
            .count()
    }
}

/// The draft's side of a slot's state (`Draft::snapshot`).
pub struct DraftSnapshot {
    filled: usize,
    /// `[layer][position][kv heads × head]`, or empty.
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// The draft's shape, from its config.json.
pub struct DraftConfig {
    pub layers: usize,
    pub embd: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub ffn: usize,
    pub eps: f32,
    pub rope_base: f64,
    /// Target layers whose next layer's block input the draft reads.
    pub targets: Vec<usize>,
    pub mask: u32,
    pub window: usize,
    pub rank: usize,
}

impl DraftConfig {
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
        let c: serde_json::Value = serde_json::from_str(&text)?;
        let d = &c["dflash_config"];
        let int = |v: &serde_json::Value, key: &str| v[key].as_u64().map(|x| x as usize).with_context(|| format!("no {key} in the draft config"));
        let config = Self {
            layers: int(&c, "num_hidden_layers")?,
            embd: int(&c, "hidden_size")?,
            heads: int(&c, "num_attention_heads")?,
            kv_heads: int(&c, "num_key_value_heads")?,
            head: int(&c, "head_dim")?,
            ffn: int(&c, "intermediate_size")?,
            eps: c["rms_norm_eps"].as_f64().context("no rms_norm_eps")? as f32,
            rope_base: c["rope_theta"].as_f64().context("no rope_theta")?,
            targets: d["target_layer_ids"].as_array().context("no target_layer_ids")?.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect(),
            mask: int(d, "mask_token_id")? as u32,
            window: int(&c, "sliding_window")?,
            rank: int(d, "selector_rank")?,
        };
        ensure!(int(d, "block_size")? == D_BLOCK, "the draft's block is not {D_BLOCK} rows");
        ensure!(int(d, "selector_top_k")? == D_TOP, "the selector does not keep {D_TOP} candidates");
        ensure!(
            int(d, "conv_kernel_size")? == D_TAPS && int(d, "conv_group_size")? == D_EMBD / D_GROUPS,
            "the kernels take two-tap convolutions in groups of 16"
        );
        ensure!(
            config.embd == D_EMBD && config.head == D_HEAD && config.kv_heads == D_KV / D_HEAD && config.heads == D_Q_PER_KV * D_KV / D_HEAD,
            "kernels/draft.metal takes 2048 wide rows, 16 query heads and 2 key-value heads of 128"
        );
        Ok(config)
    }
}

pub struct Draft<A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    pub config: DraftConfig,
    weights: Weights<A>,
    /// The tokens of the draft's vocabulary head, in the order of its rows.
    head_ids: Vec<u32>,
    file: TensorFile,
    /// The predecessor codebook of `file`, looked up once.
    predecessor_codebook: TensorFileTensor,
    context: usize,
    /// Positions of each slot's stream in the draft's KV cache.
    filled: Vec<usize>,
    mask_row: Vec<f32>,
    /// `[slot][layer][position][256]`
    keys: A::Buffer,
    values: A::Buffer,
    rope: A::Buffer,
    h: A::Buffer,
    hn: A::Buffer,
    dynamic: A::Buffer,
    xa: A::Buffer,
    q: A::Buffer,
    kb: A::Buffer,
    vb: A::Buffer,
    att: A::Buffer,
    ao: A::Buffer,
    gate: A::Buffer,
    up: A::Buffer,
    logits: A::Buffer,
    top_index: A::Buffer,
    top_value: A::Buffer,
    log_sum: A::Buffer,
    select: A::Buffer,
    /// The selector's codebooks (bf16) for the head's tokens, in the order of its rows.
    predecessor: A::Buffer,
    successor: A::Buffer,
    /// Per block, the predecessor row (bf16) of its anchor, which may lie outside the head.
    anchor_rows: A::Buffer,
    /// Per block, the head rows of the chosen path and their probabilities.
    chosen: A::Buffer,
    chosen_probability: A::Buffer,
    rows: A::Buffer,
    ctx: A::Buffer,
    ctx_n: A::Buffer,
    kx: A::Buffer,
    vx: A::Buffer,
    ctx_rows: A::Buffer,
}

fn floats<A: GpuInfrastructureInterface>(engine: &Engine<'_, A>, count: usize) -> Result<A::Buffer> {
    engine.gpu().borrow().buffer(count.max(1) * 4).legacy()
}

impl<A: GpuInfrastructureInterface> Draft<A> {
    /// Loads the draft of `dir` for the `slots` streams of `engine`, with `context`
    /// positions each. Its vocabulary head keeps the target's rows of the tokens below
    /// `vocab` (all for 0) and of the control and user-defined tokens: tokens rank roughly by
    /// frequency.
    pub fn open(
        dir: &Path,
        tensor_files: &dyn TensorFileServiceInterface,
        engine: &Engine<'_, A>,
        slots: usize,
        context: usize,
        vocab: usize,
        quantize: bool,
    ) -> Result<Self> {
        let config = DraftConfig::read(dir)?;
        ensure!(config.embd == engine.config.embd, "the draft's rows are {} wide, the target's {}", config.embd, engine.config.embd);
        let file = tensor_files.open(&FilePath::new(dir.join("model.safetensors"))).legacy()?;
        // With `quantize`, the matrices become Q8_0: half the bytes of bf16 to read per cycle.
        let mut quantized = Vec::new();
        for (name, view) in file.tensors() {
            let dims: Vec<usize> = view.shape().iter().rev().copied().collect();
            if quantize && !name.contains("codebook") && dims.len() == 2 && dims[0].is_multiple_of(256) && name.ends_with(".weight") {
                let bytes = file.bytes(view);
                let mut values = vec![0f32; bytes.len() / 2];
                dequantize(GgmlType::Bf16, bytes, &mut values);
                quantized.push((name.clone(), quantize_q8_0(&values)));
            }
        }
        let mut sources = Vec::new();
        for (name, view) in file.tensors() {
            if name.contains("codebook") {
                continue;
            }
            let dims: Vec<usize> = view.shape().iter().rev().copied().collect();
            let matrix = dims.len() == 2 && dims[0].is_multiple_of(256) && name.ends_with(".weight");
            let source = match quantized.iter().find(|(n, _)| n == name) {
                Some((_, bytes)) => Source { name: name.clone(), ty: GgmlType::Q8_0, dims, bytes, matrix },
                None => Source { name: name.clone(), ty: GgmlType::Bf16, dims, bytes: file.bytes(view), matrix },
            };
            sources.push(source);
        }
        let gguf = engine.gguf();
        let output = gguf.tensor("output.weight")?;
        let types = gguf.meta_u64_array("tokenizer.ggml.token_type")?;
        let bound = if vocab == 0 { engine.config.vocab } else { vocab };
        let head_ids: Vec<u32> = (0..engine.config.vocab).filter(|&id| id < bound || matches!(types.get(id), Some(3 | 4))).map(|id| id as u32).collect();
        let head_rows = head_ids.len();
        let head_bytes: Vec<u8> = head_ids.iter().flat_map(|&id| gguf.row_bytes(output, id as usize, 1).iter().copied()).collect();
        sources.push(Source { name: HEAD.to_owned(), ty: output.ty, dims: vec![engine.config.embd, head_ids.len()], bytes: &head_bytes, matrix: true });
        let weights = Weights::from_sources(&engine.gpu().borrow(), engine.settled(), &sources, |_, _| ())?;
        let codebook = |name: &str| -> Result<Vec<u8>> {
            let table = file.bytes(&tensor_files.tensor(&file, name).legacy()?);
            let width = config.rank * 2;
            Ok(head_ids.iter().flat_map(|&id| table[id as usize * width..(id as usize + 1) * width].iter().copied()).collect())
        };
        let predecessor = engine.gpu().borrow().buffer_from(&codebook("candidate_selector.predecessor_codebook")?).legacy()?;
        let successor = engine.gpu().borrow().buffer_from(&codebook("candidate_selector.successor_codebook")?).legacy()?;
        let half = config.head / 2;
        let mut table = Vec::with_capacity(context * half * 2);
        for pos in 0..context {
            for i in 0..half {
                let theta = pos as f64 * config.rope_base.powf(-2.0 * i as f64 / config.head as f64);
                let (sin, cos) = theta.sin_cos();
                table.extend_from_slice(&[cos as f32, sin as f32]);
            }
        }
        let mut mask_row = vec![0f32; config.embd];
        engine.embedding(config.mask, &mut mask_row)?;
        // A proposal runs up to VERIFY_ROWS rows (8 blocks); an ingest up to MAX_ROWS.
        let (r, v, e, kv) = (MAX_ROWS, VERIFY_ROWS, config.embd, config.kv_heads * config.head);
        let cache = slots * config.layers * context * kv;
        Ok(Self {
            head_ids,
            keys: floats(engine, cache)?,
            values: floats(engine, cache)?,
            rope: engine.gpu().borrow().buffer_from(&table).legacy()?,
            h: floats(engine, v * e)?,
            hn: floats(engine, v * e)?,
            dynamic: floats(engine, v * 512)?,
            xa: floats(engine, v * e)?,
            q: floats(engine, v * config.heads * config.head)?,
            kb: floats(engine, v * kv)?,
            vb: floats(engine, v * kv)?,
            att: floats(engine, v * config.heads * config.head)?,
            ao: floats(engine, v * e)?,
            gate: floats(engine, v * config.ffn)?,
            up: floats(engine, v * config.ffn)?,
            logits: floats(engine, v * head_rows)?,
            top_index: floats(engine, v * D_TOP)?,
            top_value: floats(engine, v * D_TOP)?,
            log_sum: floats(engine, v)?,
            select: floats(engine, v * config.rank)?,
            predecessor,
            successor,
            anchor_rows: engine.gpu().borrow().buffer(v / D_BLOCK * config.rank * 2).legacy()?,
            chosen: floats(engine, v)?,
            chosen_probability: floats(engine, v)?,
            rows: engine.gpu().borrow().buffer(v * size_of::<DraftRow>()).legacy()?,
            ctx: floats(engine, r * e)?,
            ctx_n: floats(engine, r * e)?,
            kx: floats(engine, r * kv)?,
            vx: floats(engine, r * kv)?,
            ctx_rows: engine.gpu().borrow().buffer(r * size_of::<DraftRow>()).legacy()?,
            filled: vec![0; slots],
            mask_row,
            context,
            weights,
            predecessor_codebook: tensor_files.tensor(&file, "candidate_selector.predecessor_codebook").legacy()?,
            file,
            config,
        })
    }

    pub fn weight_bytes(&self, engine: &Engine<'_, A>) -> usize {
        self.weights.bytes(&engine.gpu().borrow())
    }

    /// Forgets the stream of `slot`.
    pub fn reset(&mut self, slot: usize) {
        self.filled[slot] = 0;
    }

    /// The positions of `slot`'s stream, and with `kv` their keys and values: what `restore`
    /// needs to resume the stream there (`Engine::snapshot`).
    pub fn snapshot(&self, engine: &Engine<'_, A>, slot: usize, kv: bool) -> DraftSnapshot {
        let filled = self.filled[slot];
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        if kv {
            let row = self.config.kv_heads * self.config.head;
            for layer in 0..self.config.layers {
                let at = (slot * self.config.layers + layer) * self.context * row;
                keys.extend_from_slice(&engine.gpu().borrow().read::<f32>(&self.keys, engine.settled())[at..at + filled * row]);
                values.extend_from_slice(&engine.gpu().borrow().read::<f32>(&self.values, engine.settled())[at..at + filled * row]);
            }
        }
        DraftSnapshot { filled, keys, values }
    }

    /// Resumes in `slot` the stream that `snapshot` closes (`Engine::restore`).
    pub fn restore(&mut self, engine: &Engine<'_, A>, slot: usize, snapshot: &DraftSnapshot) {
        if !snapshot.keys.is_empty() {
            let row = self.config.kv_heads * self.config.head;
            let len = snapshot.filled * row;
            for layer in 0..self.config.layers {
                let at = (slot * self.config.layers + layer) * self.context * row;
                let from = layer * len..(layer + 1) * len;
                engine.gpu().borrow().write::<f32>(&mut self.keys, engine.settled())[at..at + len].copy_from_slice(&snapshot.keys[from.clone()]);
                engine.gpu().borrow().write::<f32>(&mut self.values, engine.settled())[at..at + len].copy_from_slice(&snapshot.values[from]);
            }
        }
        self.filled[slot] = snapshot.filled;
    }

    fn vector(&self, name: &str) -> Result<Bind<'_, A::Buffer>> {
        Ok(Bind::new(&self.weights.vectors, self.weights.vector(name)?))
    }

    fn step(&self) -> DraftStep {
        DraftStep {
            layers: self.config.layers as u32,
            context: self.context as u32,
            window: self.config.window as u32,
            eps: self.config.eps,
            scale: 1.0 / (self.config.head as f32).sqrt(),
            ..DraftStep::default()
        }
    }

    /// Adds to the KV cache of each `(slot, first, count)` the rows `first .. first + count`
    /// of the target's last cycle: the next `count` tokens of the slot's stream.
    pub fn ingest(&mut self, engine: &Engine<'_, A>, entries: &[(usize, usize, usize)]) -> Result<()> {
        let total: usize = entries.iter().map(|e| e.2).sum();
        ensure!(total <= MAX_ROWS, "a draft ingests up to {MAX_ROWS} rows at once");
        if total == 0 {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(total);
        for &(slot, _, count) in entries {
            ensure!(self.filled[slot] + count <= self.context, "the draft's cache of slot {slot} is full");
            rows.extend((0..count).map(|i| DraftRow { slot: slot as u32, pos: (self.filled[slot] + i) as u32, first: 0, unused: 0 }));
            self.filled[slot] += count;
        }
        engine.gpu().borrow().write::<DraftRow>(&mut self.ctx_rows, engine.settled())[..total].copy_from_slice(&rows);
        let (e, width) = (self.config.embd, self.config.targets.len() * self.config.embd);
        let mut cmd = engine.commands()?;
        let mut at = 0;
        for &(_, first, count) in entries {
            engine.linear_with(
                &mut cmd,
                &self.weights,
                "fc.weight",
                Bind::new(engine.captures(), first * width * 4),
                Bind::new(&self.ctx, at * e * 4),
                count,
            )?;
            at += count;
        }
        let step = self.step();
        engine.dispatch(
            &mut cmd,
            "draft_norm",
            &[(&self.ctx).into(), self.vector("hidden_norm.weight")?, (&self.ctx_n).into()],
            step,
            Launch::linear(total, 256),
        )?;
        for l in 0..self.config.layers {
            let p = format!("layers.{l}.self_attn.");
            engine.linear_with(&mut cmd, &self.weights, &format!("{p}k_proj.weight"), &self.ctx_n, &self.kx, total)?;
            engine.linear_with(&mut cmd, &self.weights, &format!("{p}v_proj.weight"), &self.ctx_n, &self.vx, total)?;
            let binds = [
                (&self.kx).into(),
                (&self.vx).into(),
                self.vector(&format!("{p}k_norm.weight"))?,
                (&self.rope).into(),
                (&self.ctx_rows).into(),
                (&self.keys).into(),
                (&self.values).into(),
            ];
            let step = DraftStep { layer: l as u32, ..step };
            engine.dispatch(&mut cmd, "kv_store", &binds, step, Launch::new([total, self.config.kv_heads, 1], [32, 1, 1], 0))?;
        }
        engine.finish(cmd)?;
        Ok(())
    }

    /// Proposes the 7 tokens after the `anchor` of each `(slot, anchor)`: the anchor is the
    /// token after the last one ingested for the slot. Each proposal comes with the draft's
    /// probability of each of its tokens.
    pub fn propose(&mut self, engine: &Engine<'_, A>, requests: &[(usize, u32)]) -> Result<Vec<Proposal>> {
        let n = requests.len() * D_BLOCK;
        ensure!(n <= VERIFY_ROWS, "a draft runs up to {} blocks at once", VERIFY_ROWS / D_BLOCK);
        let e = self.config.embd;
        {
            let h = engine.gpu().borrow().write::<f32>(&mut self.h, engine.settled());
            let rows = engine.gpu().borrow().write::<DraftRow>(&mut self.rows, engine.settled());
            for (b, &(slot, anchor)) in requests.iter().enumerate() {
                ensure!(self.filled[slot] + D_BLOCK <= self.context, "the draft's cache of slot {slot} is full");
                engine.embedding(anchor, &mut h[b * D_BLOCK * e..(b * D_BLOCK + 1) * e])?;
                for r in 0..D_BLOCK {
                    if r > 0 {
                        h[(b * D_BLOCK + r) * e..(b * D_BLOCK + r + 1) * e].copy_from_slice(&self.mask_row);
                    }
                    rows[b * D_BLOCK + r] = DraftRow { slot: slot as u32, pos: (self.filled[slot] + r) as u32, first: (b * D_BLOCK) as u32, unused: 0 };
                }
            }
        }
        {
            let table = self.file.bytes(&self.predecessor_codebook);
            let width = self.config.rank * 2;
            let anchors = engine.gpu().borrow().write::<u8>(&mut self.anchor_rows, engine.settled());
            for (b, &(_, anchor)) in requests.iter().enumerate() {
                anchors[b * width..(b + 1) * width].copy_from_slice(&table[anchor as usize * width..(anchor as usize + 1) * width]);
            }
        }
        let mut cmd = engine.commands()?;
        for l in 0..self.config.layers {
            self.layer(engine, &mut cmd, l, n)?;
        }
        let step = self.step();
        engine.dispatch(&mut cmd, "draft_norm", &[(&self.h).into(), self.vector("norm.weight")?, (&self.hn).into()], step, Launch::linear(n, 256))?;
        engine.linear_with(&mut cmd, &self.weights, HEAD, &self.hn, &self.logits, n)?;
        let threads = (engine.max_threads("top_k")?.min(1024) / 32) * 32;
        let step = DraftStep { stride: self.head_ids.len() as u32, ..step };
        let binds = [(&self.logits).into(), (&self.top_index).into(), (&self.top_value).into(), (&self.log_sum).into()];
        engine.dispatch(&mut cmd, "top_k", &binds, step, Launch::linear(n, threads))?;
        engine.linear_with(&mut cmd, &self.weights, "candidate_selector.hidden_projection.weight", &self.hn, &self.select, n)?;
        let binds = [
            (&self.top_index).into(),
            (&self.top_value).into(),
            (&self.select).into(),
            (&self.log_sum).into(),
            (&self.predecessor).into(),
            (&self.successor).into(),
            (&self.anchor_rows).into(),
            (&self.chosen).into(),
            (&self.chosen_probability).into(),
        ];
        let step = DraftStep { stride: self.config.rank as u32, ..step };
        engine.dispatch(&mut cmd, "draft_select", &binds, step, Launch::linear(requests.len(), 32))?;
        let (settled, _) = engine.finish(cmd)?;
        let chosen = engine.gpu().borrow().read::<u32>(&self.chosen, &settled);
        let probability = engine.gpu().borrow().read::<f32>(&self.chosen_probability, &settled);
        Ok((0..requests.len())
            .map(|b| {
                let mut path = Proposal::default();
                for k in 0..D_BLOCK - 1 {
                    path.tokens[k] = self.head_ids[chosen[b * (D_BLOCK - 1) + k] as usize];
                    path.probabilities[k] = probability[b * (D_BLOCK - 1) + k];
                }
                path
            })
            .collect())
    }

    /// One draft layer on the `n` block rows of `h`.
    fn layer(&self, engine: &Engine<'_, A>, cmd: &mut GpuCommands<A>, l: usize, n: usize) -> Result<()> {
        let c = &self.config;
        let p = format!("layers.{l}.");
        let step = DraftStep { layer: l as u32, ..self.step() };
        let w = &self.weights;
        let conv = Launch::new([c.embd / 256, n, 1], [256, 1, 1], 0);
        // Attention, between the two sides of its convolution.
        engine.dispatch(
            cmd,
            "draft_norm",
            &[(&self.h).into(), self.vector(&format!("{p}input_layernorm.weight"))?, (&self.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        engine.linear_with(cmd, w, &format!("{p}attention_conv.kernel_projection.weight"), &self.hn, &self.dynamic, n)?;
        let base = self.vector(&format!("{p}attention_conv.base_kernel"))?;
        engine.dispatch(cmd, "dyn_conv", &[(&self.hn).into(), (&self.dynamic).into(), base, (&self.xa).into()], step, conv)?;
        let a = format!("{p}self_attn.");
        engine.linear_with(cmd, w, &format!("{a}q_proj.weight"), &self.xa, &self.q, n)?;
        engine.linear_with(cmd, w, &format!("{a}k_proj.weight"), &self.xa, &self.kb, n)?;
        engine.linear_with(cmd, w, &format!("{a}v_proj.weight"), &self.xa, &self.vb, n)?;
        let mut heads = |x: &A::Buffer, norm: &str, heads: usize, stride: usize| -> Result<()> {
            let step = DraftStep { heads: heads as u32, stride: stride as u32, ..step };
            let binds = [x.into(), self.vector(norm)?, (&self.rope).into(), (&self.rows).into()];
            engine.dispatch(cmd, "head_norm_rope", &binds, step, Launch::new([n, heads, 1], [32, 1, 1], 0))
        };
        heads(&self.q, &format!("{a}q_norm.weight"), c.heads, c.heads * c.head)?;
        heads(&self.kb, &format!("{a}k_norm.weight"), c.kv_heads, c.kv_heads * c.head)?;
        let binds =
            [(&self.q).into(), (&self.kb).into(), (&self.vb).into(), (&self.keys).into(), (&self.values).into(), (&self.rows).into(), (&self.att).into()];
        engine.dispatch(cmd, "draft_attend", &binds, step, Launch::new([n, c.kv_heads, 1], [32 * c.heads / c.kv_heads, 1, 1], 0))?;
        engine.linear_with(cmd, w, &format!("{a}o_proj.weight"), &self.att, &self.ao, n)?;
        let finish = DraftStep { side: 1, accumulate: 1, ..step };
        engine.dispatch(cmd, "dyn_conv", &[(&self.ao).into(), (&self.dynamic).into(), base, (&self.h).into()], finish, conv)?;
        // The MLP, between the two sides of its convolution.
        engine.dispatch(
            cmd,
            "draft_norm",
            &[(&self.h).into(), self.vector(&format!("{p}post_attention_layernorm.weight"))?, (&self.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        engine.linear_with(cmd, w, &format!("{p}mlp_conv.kernel_projection.weight"), &self.hn, &self.dynamic, n)?;
        let base = self.vector(&format!("{p}mlp_conv.base_kernel"))?;
        engine.dispatch(cmd, "dyn_conv", &[(&self.hn).into(), (&self.dynamic).into(), base, (&self.xa).into()], step, conv)?;
        engine.linear_with(cmd, w, &format!("{p}mlp.gate_proj.weight"), &self.xa, &self.gate, n)?;
        engine.linear_with(cmd, w, &format!("{p}mlp.up_proj.weight"), &self.xa, &self.up, n)?;
        let total = n * c.ffn;
        let silu = Step { width: total as u32, ..Step::default() };
        engine.dispatch(cmd, "silu_mul", &[(&self.gate).into(), (&self.up).into()], silu, Launch::linear(total.div_ceil(256), 256))?;
        engine.linear_with(cmd, w, &format!("{p}mlp.down_proj.weight"), &self.gate, &self.ao, n)?;
        engine.dispatch(cmd, "dyn_conv", &[(&self.ao).into(), (&self.dynamic).into(), base, (&self.h).into()], finish, conv)
    }
}
