//! A plain CPU forward pass of Qwen4-35B-A3B: the reference the GPU kernels are checked against.
//!
//! It follows llama.cpp's `qwen4exp` graph (MIT, `src/models/qwen4exp.cpp`) operation by
//! operation, in f32, on weights dequantized exactly. It is slow and simple on purpose.
//! The attention is dense: QSA keeps every token while the context fits the indexer's budget
//! (2048 tokens), and this reference refuses longer contexts.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use anyhow::{Context, Result, bail, ensure};

use crate::legacy::formats::quant::dequantize;
use crate::legacy::model::config::{Config, Ple};
use crate::legacy::model::target_file::{Gguf, TensorInfo};

fn workers() -> usize {
    thread::available_parallelism().map(usize::from).unwrap_or(4)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// 1 / RMS of `x`, with `eps` added to the mean square.
fn inv_rms(x: &[f32], eps: f32) -> f32 {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

/// A matrix of the GGUF: `rows` outputs of `cols` inputs, starting at row `first` (one expert
/// of an expert tensor is a range of its rows).
#[derive(Clone, Copy)]
struct Matrix<'a> {
    gguf: &'a Gguf,
    info: &'a TensorInfo,
    first: usize,
    rows: usize,
}

impl Matrix<'_> {
    fn cols(&self) -> usize {
        self.info.row_len()
    }

    /// `y[t][o] = Σ_i W[o][i] x[t][i]` for the tokens of `x` (laid out `[t][cols]`), on all cores.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let tokens = x.len() / self.cols();
        let threads = workers().min(self.rows.div_ceil(32)).max(1);
        let chunk = self.rows.div_ceil(threads);
        let parts: Vec<(usize, Vec<f32>)> = thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = ((i * chunk).min(self.rows), ((i + 1) * chunk).min(self.rows));
                    s.spawn(move || (a, self.rows_times(a, b, x, tokens)))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("matrix worker")).collect()
        });
        let mut out = vec![0f32; tokens * self.rows];
        for (a, part) in parts {
            for (r, values) in part.chunks_exact(tokens.max(1)).enumerate() {
                for (t, &v) in values.iter().enumerate() {
                    out[t * self.rows + a + r] = v;
                }
            }
        }
        out
    }

    /// The same product on the calling thread.
    fn apply_here(&self, x: &[f32]) -> Vec<f32> {
        let tokens = x.len() / self.cols();
        let part = self.rows_times(0, self.rows, x, tokens);
        let mut out = vec![0f32; tokens * self.rows];
        for (r, values) in part.chunks_exact(tokens.max(1)).enumerate() {
            for (t, &v) in values.iter().enumerate() {
                out[t * self.rows + r] = v;
            }
        }
        out
    }

    /// Rows `a..b`, each against every token: `[row][token]`.
    fn rows_times(&self, a: usize, b: usize, x: &[f32], tokens: usize) -> Vec<f32> {
        let cols = self.cols();
        let mut w = vec![0f32; cols];
        let mut out = Vec::with_capacity((b - a) * tokens);
        for r in a..b {
            dequantize(self.info.ty, self.gguf.row_bytes(self.info, self.first + r, 1), &mut w);
            for t in 0..tokens {
                out.push(dot(&w, &x[t * cols..(t + 1) * cols]));
            }
        }
        out
    }
}

enum LayerState {
    Gdn {
        /// The last `kernel - 1` inputs of the short convolution, oldest first.
        conv: Vec<f32>,
        /// One `head × head` state per value head, stored transposed: `m[j * head + i] = S[i][j]`.
        state: Vec<f32>,
    },
    Attention {
        /// Normed and rotated keys, `[position][kv_heads × head]`.
        keys: Vec<f32>,
        values: Vec<f32>,
    },
}

/// The hidden states DFlash2 reads: the mean of the streams after some layers.
pub struct Taps {
    pub layers: Vec<usize>,
    /// `[token][layer][embd]` for the tokens of the last forward.
    pub values: Vec<f32>,
}

pub struct Reference<'a> {
    gguf: &'a Gguf,
    pub config: Config,
    /// Every token of the sequence so far.
    tokens: Vec<u32>,
    layers: Vec<LayerState>,
    /// The last `(kernel - 1) × ngram` normalized PLE rows, oldest first.
    ple_history: Vec<f32>,
    pub taps: Taps,
}

impl<'a> Reference<'a> {
    pub fn new(gguf: &'a Gguf, taps: Vec<usize>) -> Result<Self> {
        let config = Config::from_gguf(gguf)?;
        let g = &config.gdn;
        let layers = config
            .recurrent
            .iter()
            .map(|&recurrent| {
                if recurrent {
                    LayerState::Gdn { conv: vec![0.0; (g.conv_kernel - 1) * g.conv_dim()], state: vec![0.0; g.value_heads * g.head * g.head] }
                } else {
                    LayerState::Attention { keys: Vec::new(), values: Vec::new() }
                }
            })
            .collect();
        let history = (config.ple.conv_kernel - 1) * config.ple.ngram * config.streams * config.embd;
        Ok(Self { gguf, config, tokens: Vec::new(), layers, ple_history: vec![0.0; history], taps: Taps { layers: taps, values: Vec::new() } })
    }

    fn matrix(&self, name: &str) -> Result<Matrix<'a>> {
        let info = self.gguf.tensor(name)?;
        Ok(Matrix { gguf: self.gguf, info, first: 0, rows: info.rows() })
    }

    fn expert(&self, name: &str, expert: usize) -> Result<Matrix<'a>> {
        let info = self.gguf.tensor(name)?;
        ensure!(info.dims.len() == 3, "{name} is not an expert tensor");
        let rows = info.dims[1] as usize;
        Ok(Matrix { gguf: self.gguf, info, first: expert * rows, rows })
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.gguf.tensor(name)?;
        let count: usize = info.dims.iter().map(|&d| d as usize).product();
        let mut out = vec![0f32; count];
        dequantize(info.ty, self.gguf.bytes(info), &mut out);
        Ok(out)
    }

    /// Runs `tokens` after the sequence so far and returns the final hidden state of each,
    /// `[token][embd]`, before the LM head.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let (e, streams) = (self.config.embd, self.config.streams);
        let count = tokens.len();
        let start = self.tokens.len();
        self.tokens.extend_from_slice(tokens);

        let embd = self.gguf.tensor("token_embd.weight")?;
        let mut res = vec![0f32; count * streams * e];
        let mut row = vec![0f32; e];
        for (t, &token) in tokens.iter().enumerate() {
            dequantize(embd.ty, self.gguf.row_bytes(embd, token as usize, 1), &mut row);
            for s in 0..streams {
                res[(t * streams + s) * e..][..e].copy_from_slice(&row);
            }
        }

        let tap_count = self.taps.layers.len();
        self.taps.values = vec![0.0; count * tap_count * e];
        for il in 0..self.config.layers {
            if il == self.config.ple.layer {
                self.ple(&mut res, start, count)?;
            }
            let p = format!("blk.{il}.");
            let (mixed, inject) =
                self.hc_mix(&res, &format!("{p}hc_attn_norm.weight"), &format!("{p}hc_attn_down_inject.weight"), &format!("{p}hc_attn_up.weight"))?;
            let out = if self.config.recurrent[il] { self.gdn(il, &mixed)? } else { self.attention(il, &mixed, start)? };
            self.combine(&mut res, &out, &inject);
            let (mixed, inject) =
                self.hc_mix(&res, &format!("{p}hc_ffn_norm.weight"), &format!("{p}hc_ffn_down_inject.weight"), &format!("{p}hc_ffn_up.weight"))?;
            let out = self.ffn(il, &mixed)?;
            self.combine(&mut res, &out, &inject);
            if let Some(k) = self.taps.layers.iter().position(|&l| l == il) {
                for t in 0..count {
                    let tap = &mut self.taps.values[(t * tap_count + k) * e..][..e];
                    for s in 0..streams {
                        for (d, v) in tap.iter_mut().enumerate() {
                            *v += res[(t * streams + s) * e + d] / streams as f32;
                        }
                    }
                }
            }
        }
        let (mixed, _) = self.hc_mix(&res, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")?;
        Ok(mixed)
    }

    /// The logits of one final hidden state.
    pub fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        Ok(self.matrix("output.weight")?.apply(hidden))
    }

    /// The hyper-connection mixer: the block input of the streams `res` (`[token][stream][embd]`)
    /// and, when the mixer has them, the weights `[token][stream]` its output is added back with.
    fn hc_mix(&self, res: &[f32], norm: &str, down: &str, up: &str) -> Result<(Vec<f32>, Vec<f32>)> {
        let (e, streams, eps, rank) = (self.config.embd, self.config.streams, self.config.eps, self.config.hc_rank);
        let count = res.len() / (streams * e);
        let gamma = self.vector(norm)?;
        let mut xn = vec![0f32; res.len()];
        for t in 0..count {
            for s in 0..streams {
                let at = (t * streams + s) * e;
                let inv = inv_rms(&res[at..at + e], eps);
                for d in 0..e {
                    xn[at + d] = res[at + d] * inv * gamma[s * e + d];
                }
            }
        }
        let down = self.matrix(down)?;
        let width = down.rows;
        let lo = down.apply(&xn);
        let scale = 1.0 / streams as f32;
        let mut act = vec![0f32; count * rank];
        let mut inject = Vec::new();
        for t in 0..count {
            for r in 0..rank {
                act[t * rank + r] = silu(lo[t * width + r] * scale);
            }
            for s in 0..width - rank {
                inject.push(lo[t * width + rank + s] * scale);
            }
        }
        let gate = self.matrix(up)?.apply(&act);
        let mut mixed = vec![0f32; count * e];
        for t in 0..count {
            for s in 0..streams {
                let at = (t * streams + s) * e;
                for d in 0..e {
                    mixed[t * e + d] += xn[at + d] * sigmoid(gate[at + d]) * scale;
                }
            }
        }
        Ok((mixed, inject))
    }

    /// Adds a block output to every stream, each with its weight `2 sigmoid(inject)`.
    fn combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let (e, streams) = (self.config.embd, self.config.streams);
        for (t, block) in out.chunks_exact(e).enumerate() {
            for s in 0..streams {
                let w = 2.0 * sigmoid(inject[t * streams + s]);
                let at = (t * streams + s) * e;
                for d in 0..e {
                    res[at + d] += block[d] * w;
                }
            }
        }
    }

    /// Gated DeltaNet token mixer.
    fn gdn(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let g = self.config.gdn.clone();
        let (hd, kh, vh, kernel, eps) = (g.head, g.key_heads, g.value_heads, g.conv_kernel, self.config.eps);
        let cd = g.conv_dim();
        let p = format!("blk.{il}.");
        let qkvz_m = self.matrix(&format!("{p}attn_qkv_gate.weight"))?;
        let width = qkvz_m.rows;
        ensure!(width == cd + g.value_dim(), "attn_qkv_gate holds q, k, v and z");
        let qkvz = qkvz_m.apply(x);
        let ba = self.matrix(&format!("{p}ssm_beta_alpha.weight"))?.apply(x);
        let dt = self.vector(&format!("{p}ssm_dt.bias"))?;
        let a = self.vector(&format!("{p}ssm_a"))?;
        let conv_w = self.vector(&format!("{p}ssm_conv1d.weight"))?;
        let norm_w = self.vector(&format!("{p}ssm_norm.weight"))?;
        let count = x.len() / self.config.embd;
        let LayerState::Gdn { conv, state } = &mut self.layers[il] else { bail!("layer {il} is not recurrent") };

        let scale = 1.0 / (hd as f32).sqrt();
        let mut y = vec![0f32; count * g.value_dim()];
        let mut co = vec![0f32; cd];
        for t in 0..count {
            let row = &qkvz[t * width..(t + 1) * width];
            let (qkv, z) = row.split_at(cd);
            for c in 0..cd {
                let mut s = conv_w[c * kernel + kernel - 1] * qkv[c];
                for k in 0..kernel - 1 {
                    s += conv_w[c * kernel + k] * conv[k * cd + c];
                }
                co[c] = silu(s);
            }
            conv.copy_within(cd.., 0);
            conv[(kernel - 2) * cd..].copy_from_slice(qkv);

            let (q, rest) = co.split_at_mut(kh * hd);
            let (k, v) = rest.split_at_mut(kh * hd);
            for h in 0..kh {
                for part in [&mut q[h * hd..(h + 1) * hd], &mut k[h * hd..(h + 1) * hd]] {
                    let norm = 1.0 / (part.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    part.iter_mut().for_each(|v| *v *= norm);
                }
            }
            let ba_t = &ba[t * 2 * vh..(t + 1) * 2 * vh];
            let mut out = vec![0f32; hd];
            for h in 0..vh {
                let beta = sigmoid(ba_t[h]);
                let decay = (softplus(ba_t[vh + h] + dt[h]) * a[h]).exp();
                let kq = h % kh;
                let (kk, qq, vv) = (&k[kq * hd..(kq + 1) * hd], &q[kq * hd..(kq + 1) * hd], &v[h * hd..(h + 1) * hd]);
                let m = &mut state[h * hd * hd..(h + 1) * hd * hd];
                m.iter_mut().for_each(|s| *s *= decay);
                for j in 0..hd {
                    let col = &mut m[j * hd..(j + 1) * hd];
                    let delta = (vv[j] - dot(col, kk)) * beta;
                    for i in 0..hd {
                        col[i] += kk[i] * delta;
                    }
                    out[j] = dot(col, qq) * scale;
                }
                let inv = inv_rms(&out, eps);
                for j in 0..hd {
                    y[t * g.value_dim() + h * hd + j] = out[j] * inv * norm_w[j] * sigmoid(z[h * hd + j]);
                }
            }
        }
        Ok(self.matrix(&format!("{p}ssm_out.weight"))?.apply(&y))
    }

    /// QSA attention over every earlier token (dense while the context fits the indexer budget).
    fn attention(&mut self, il: usize, x: &[f32], start: usize) -> Result<Vec<f32>> {
        let a = self.config.attn.clone();
        let (nh, nkv, hd, eps) = (a.heads, a.kv_heads, a.head, self.config.eps);
        let count = x.len() / self.config.embd;
        ensure!(start + count <= a.indexer_top_k, "the reference attends densely, up to {} tokens", a.indexer_top_k);
        let p = format!("blk.{il}.");
        let qg = self.matrix(&format!("{p}attn_q.weight"))?.apply(x);
        let kx = self.matrix(&format!("{p}attn_k.weight"))?.apply(x);
        let vx = self.matrix(&format!("{p}attn_v.weight"))?.apply(x);
        let qn = self.vector(&format!("{p}attn_q_norm.weight"))?;
        let kn = self.vector(&format!("{p}attn_k_norm.weight"))?;
        let LayerState::Attention { keys, values } = &mut self.layers[il] else { bail!("layer {il} is not an attention layer") };

        let mut queries = vec![0f32; count * nh * hd];
        for t in 0..count {
            let pos = start + t;
            for h in 0..nh {
                let src = &qg[(t * nh + h) * 2 * hd..][..hd];
                let dst = &mut queries[(t * nh + h) * hd..][..hd];
                let inv = inv_rms(src, eps);
                for d in 0..hd {
                    dst[d] = src[d] * inv * qn[d];
                }
                rope(dst, pos, a.rope_dims, a.rope_base);
            }
            for h in 0..nkv {
                let src = &kx[(t * nkv + h) * hd..][..hd];
                let inv = inv_rms(src, eps);
                let mut k: Vec<f32> = (0..hd).map(|d| src[d] * inv * kn[d]).collect();
                rope(&mut k, pos, a.rope_dims, a.rope_base);
                keys.extend_from_slice(&k);
            }
            values.extend_from_slice(&vx[t * nkv * hd..(t + 1) * nkv * hd]);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut out = vec![0f32; count * nh * hd];
        for t in 0..count {
            let visible = start + t + 1;
            for h in 0..nh {
                let kvh = h / group;
                let q = &queries[(t * nh + h) * hd..][..hd];
                let scores: Vec<f32> = (0..visible).map(|j| dot(q, &keys[(j * nkv + kvh) * hd..][..hd]) * scale).collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f32 = weights.iter().sum();
                let o = &mut out[(t * nh + h) * hd..][..hd];
                for (j, w) in weights.iter().enumerate() {
                    let v = &values[(j * nkv + kvh) * hd..][..hd];
                    for d in 0..hd {
                        o[d] += w / total * v[d];
                    }
                }
                let gate = &qg[(t * nh + h) * 2 * hd + hd..][..hd];
                for d in 0..hd {
                    o[d] *= sigmoid(gate[d]);
                }
            }
        }
        Ok(self.matrix(&format!("{p}attn_output.weight"))?.apply(&out))
    }

    /// The mixture of experts with its gated shared expert.
    fn ffn(&self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (e, m) = (self.config.embd, self.config.moe.clone());
        let count = x.len() / e;
        let p = format!("blk.{il}.");
        let logits = self.matrix(&format!("{p}ffn_gate_inp.weight"))?.apply(x);
        let mut routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m.experts];
        for t in 0..count {
            let l = &logits[t * m.experts..(t + 1) * m.experts];
            let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let probs: Vec<f32> = l.iter().map(|v| (v - max).exp()).collect();
            let mut order: Vec<usize> = (0..m.experts).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            let chosen = &order[..m.used];
            let total: f32 = chosen.iter().map(|&i| probs[i]).sum();
            for &i in chosen {
                routes[i].push((t, probs[i] / total));
            }
        }

        let gate_name = format!("{p}ffn_gate_exps.weight");
        let up_name = format!("{p}ffn_up_exps.weight");
        let down_name = format!("{p}ffn_down_exps.weight");
        let busy: Vec<usize> = (0..m.experts).filter(|&i| !routes[i].is_empty()).collect();
        let next = AtomicUsize::new(0);
        let results: Vec<Vec<(usize, Vec<f32>)>> = thread::scope(|s| {
            let handles: Vec<_> = (0..workers().min(busy.len()).max(1))
                .map(|_| {
                    s.spawn(|| -> Result<Vec<(usize, Vec<f32>)>> {
                        let mut done = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&expert) = busy.get(i) else { break };
                            let xs: Vec<f32> = routes[expert].iter().flat_map(|&(t, _)| x[t * e..(t + 1) * e].iter().copied()).collect();
                            let g = self.expert(&gate_name, expert)?.apply_here(&xs);
                            let u = self.expert(&up_name, expert)?.apply_here(&xs);
                            let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                            done.push((expert, self.expert(&down_name, expert)?.apply_here(&h)));
                        }
                        Ok(done)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("expert worker")).collect::<Result<_>>()
        })?;
        let mut y = vec![0f32; count * e];
        for (expert, out) in results.into_iter().flatten() {
            for (k, &(t, w)) in routes[expert].iter().enumerate() {
                for d in 0..e {
                    y[t * e + d] += w * out[k * e + d];
                }
            }
        }

        let g = self.matrix(&format!("{p}ffn_gate_shexp.weight"))?.apply(x);
        let u = self.matrix(&format!("{p}ffn_up_shexp.weight"))?.apply(x);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        let shared = self.matrix(&format!("{p}ffn_down_shexp.weight"))?.apply(&h);
        let gate_w = self.vector(&format!("{p}ffn_gate_inp_shexp.weight"))?;
        for t in 0..count {
            let gate = sigmoid(dot(&gate_w, &x[t * e..(t + 1) * e]));
            for d in 0..e {
                y[t * e + d] += gate * shared[t * e + d];
            }
        }
        Ok(y)
    }

    /// The per-layer embedding of hashed n-grams, added to every stream of layer `ple.layer`.
    fn ple(&mut self, res: &mut [f32], start: usize, count: usize) -> Result<()> {
        let (e, streams, eps) = (self.config.embd, self.config.streams, self.config.eps);
        let p = self.config.ple.clone();
        let l = format!("blk.{}.", p.layer);
        let table = self.gguf.tensor("per_layer_token_embd.weight")?;
        let mut emb = vec![0f32; count * e];
        for t in 0..count {
            for (h, row) in ple_rows(&p, &self.tokens, start + t).into_iter().enumerate() {
                dequantize(table.ty, self.gguf.row_bytes(table, row, 1), &mut emb[t * e + h * p.head..][..p.head]);
            }
        }
        let key = self.matrix(&format!("{l}ple_key.weight"))?.apply(&emb);
        let value = self.matrix(&format!("{l}ple_value.weight"))?.apply(&emb);
        let norm_key = self.vector(&format!("{l}ple_norm_key.weight"))?;
        let norm_query = self.vector(&format!("{l}ple_norm_query.weight"))?;
        let norm_conv = self.vector(&format!("{l}ple_norm_conv.weight"))?;
        let conv_w = self.vector(&format!("{l}ple_conv1d.weight"))?;
        let width = streams * e;
        let (kernel, dilation) = (p.conv_kernel, p.ngram);
        let hist = (kernel - 1) * dilation;
        ensure!(conv_w.len() == width * kernel, "ple_conv1d holds one kernel per channel");

        for t in 0..count {
            let mut gated = vec![0f32; width];
            for s in 0..streams {
                let k = &key[t * width + s * e..][..e];
                let kinv = inv_rms(k, eps);
                let q = &res[(t * streams + s) * e..][..e];
                let qinv = inv_rms(q, eps);
                let score: f32 = (0..e).map(|d| k[d] * kinv * norm_key[s * e + d] * q[d] * qinv * norm_query[s * e + d]).sum::<f32>() / (e as f32).sqrt();
                let gate = sigmoid(score.signum() * score.abs().max(1e-6).sqrt());
                for d in 0..e {
                    gated[s * e + d] = value[t * e + d] * gate;
                }
            }
            let mut normalized = vec![0f32; width];
            for s in 0..streams {
                let inv = inv_rms(&gated[s * e..(s + 1) * e], eps);
                for d in 0..e {
                    normalized[s * e + d] = gated[s * e + d] * inv * norm_conv[s * e + d];
                }
            }
            for c in 0..width {
                let mut acc = conv_w[c * kernel + kernel - 1] * normalized[c];
                for k in 0..kernel - 1 {
                    let back = (kernel - 1 - k) * dilation;
                    acc += conv_w[c * kernel + k] * self.ple_history[(hist - back) * width + c];
                }
                let out = silu(acc);
                let (s, d) = (c / e, c % e);
                res[(t * streams + s) * e + d] += gated[c] + out;
            }
            self.ple_history.copy_within(width.., 0);
            self.ple_history[(hist - 1) * width..].copy_from_slice(&normalized);
        }
        Ok(())
    }
}

/// The table rows of the PLE n-gram hash for the token at `pos` of `tokens`: the token and
/// its predecessors, cut at the sequence start or at an end-of-sequence token.
pub fn ple_rows(p: &Ple, tokens: &[u32], pos: usize) -> Vec<usize> {
    let eos = u64::from(p.eos);
    let mut ctx = vec![u64::from(tokens[pos]); p.ngram];
    let mut cut = false;
    for s in 1..p.ngram {
        let prev = if cut || pos < s { None } else { Some(u64::from(tokens[pos - s])) };
        cut = cut || prev.is_none() || prev == Some(eos);
        ctx[s] = if cut { eos } else { prev.unwrap_or(eos) };
    }
    let mut rows = vec![0usize; p.heads()];
    for n in 2..=p.ngram {
        let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
        }
        for g in 0..p.heads_per_ngram {
            let h = (n - 2) * p.heads_per_ngram + g;
            rows[h] = (mixed % p.vocab_sizes[h] + p.offsets[h]) as usize;
        }
    }
    rows
}

/// Rotates the first `dims` values of a head as NeoX does (pairs `i`, `i + dims / 2`), the
/// IMRoPE of a text token, whose position is the same in every section.
pub fn rope(x: &mut [f32], pos: usize, dims: usize, base: f64) {
    let half = dims / 2;
    for i in 0..half {
        let theta = pos as f64 * base.powf(-2.0 * i as f64 / dims as f64);
        let (sin, cos) = theta.sin_cos();
        let (x0, x1) = (f64::from(x[i]), f64::from(x[i + half]));
        x[i] = (x0 * cos - x1 * sin) as f32;
        x[i + half] = (x0 * sin + x1 * cos) as f32;
    }
}

/// The index of the largest value.
pub fn argmax(values: &[f32]) -> usize {
    values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).map(|(i, _)| i).unwrap_or(0)
}

/// The model's greedy continuation of `prompt`: at most `max` tokens, ending at `stop`.
pub fn greedy(reference: &mut Reference<'_>, prompt: &[u32], max: usize, stop: &[u32], mut each: impl FnMut(u32, &[f32])) -> Result<Vec<u32>> {
    let hidden = reference.forward(prompt).context("prompt")?;
    let e = reference.config.embd;
    let mut last = hidden[hidden.len() - e..].to_vec();
    let mut out = Vec::new();
    while out.len() < max {
        let logits = reference.logits(&last)?;
        let token = argmax(&logits) as u32;
        each(token, &logits);
        out.push(token);
        if stop.contains(&token) {
            break;
        }
        last = reference.forward(&[token])?;
    }
    Ok(out)
}
