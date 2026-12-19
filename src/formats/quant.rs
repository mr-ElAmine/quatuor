//! Exact CPU dequantization of the GGUF tensor types this model uses.
//!
//! The arithmetic follows ggml's `dequantize_row_*` (ggml-quants.c; MIT licence, Copyright (c) 2023-2026 The ggml authors; see `THIRD_PARTY_NOTICES.md`) operation
//! for operation, so the values are bit-identical to llama.cpp's CPU reference.

use anyhow::{Result, bail};
use half::{bf16, f16};

use super::quant_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL};

const IQ1M_DELTA: f32 = 0.125;

/// Storage type of a GGUF tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq1M,
    Iq4Nl,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            20 => Self::Iq4Nl,
            22 => Self::Iq2S,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            other => bail!("unsupported GGML tensor type {other}"),
        })
    }

    /// Elements of one quantization block, and its stored bytes.
    pub const fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq2S => (256, 82),
            Self::Iq1M => (256, 56),
            Self::Iq4Nl => (32, 18),
        }
    }

    /// Stored bytes of a row of `len` elements. `len` must be a whole number of blocks.
    pub const fn row_bytes(self, len: usize) -> usize {
        let (elements, bytes) = self.block();
        assert!(len.is_multiple_of(elements), "a row holds whole quantization blocks");
        len / elements * bytes
    }

    /// Name of the format in the kernel names (`linear_<name>_...`), when kernels exist for it.
    pub const fn kernel_name(self) -> Option<&'static str> {
        Some(match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Iq2Xxs => "iq2_xxs",
            Self::Iq2Xs => "iq2_xs",
            Self::Iq2S => "iq2_s",
            Self::Iq1M => "iq1_m",
            Self::Iq4Nl => "iq4_nl",
            Self::F16 => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq2S => "IQ2_S",
            Self::Iq1M => "IQ1_M",
            Self::Iq4Nl => "IQ4_NL",
        }
    }
}

/// Dequantizes `out.len()` elements stored as `ty` in `bytes`.
///
/// `out.len()` must be a whole number of blocks and `bytes` must hold exactly those blocks.
pub fn dequantize(ty: GgmlType, bytes: &[u8], out: &mut [f32]) {
    let (elements, block_bytes) = ty.block();
    assert_eq!(out.len() % elements, 0, "whole quantization blocks");
    assert_eq!(bytes.len(), out.len() / elements * block_bytes, "byte count of the blocks");
    let blocks = bytes.chunks_exact(block_bytes).zip(out.chunks_exact_mut(elements));
    match ty {
        GgmlType::F32 => {
            for (b, y) in blocks {
                y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        GgmlType::F16 => {
            for (b, y) in blocks {
                y[0] = f16::from_le_bytes([b[0], b[1]]).to_f32();
            }
        }
        GgmlType::Bf16 => {
            for (b, y) in blocks {
                y[0] = bf16::from_le_bytes([b[0], b[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => blocks.for_each(|(b, y)| q8_0(b, y)),
        GgmlType::Q4K => blocks.for_each(|(b, y)| q4_k(b, y)),
        GgmlType::Q5K => blocks.for_each(|(b, y)| q5_k(b, y)),
        GgmlType::Iq2Xxs => blocks.for_each(|(b, y)| iq2_xxs(b, y)),
        GgmlType::Iq2Xs => blocks.for_each(|(b, y)| iq2_xs(b, y)),
        GgmlType::Iq2S => blocks.for_each(|(b, y)| iq2_s(b, y)),
        GgmlType::Iq1M => blocks.for_each(|(b, y)| iq1_m(b, y)),
        GgmlType::Iq4Nl => blocks.for_each(|(b, y)| iq4_nl(b, y)),
    }
}

fn half_at(bytes: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// `values` as Q8_0 blocks (ggml `quantize_row_q8_0_ref`): per 32 values, d = max |x| / 127
/// as a half, then round(x / d) as int8. `values.len()` must be a multiple of 32.
pub fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0, "whole Q8_0 blocks");
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.as_chunks::<32>().0 {
        let most = block.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = most / 127.0;
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend(block.iter().map(|&v| (v * inverse).round() as i8 as u8));
    }
    out
}

/// block_q8_0: half d, then 32 int8.
fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    for (out, &q) in y.iter_mut().zip(&b[2..34]) {
        *out = f32::from(q as i8) * d;
    }
}

/// The 6-bit scale and min of sub-block `j` of a K-quant block (ggml `get_scale_min_k4`).
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) }
}

/// block_q4_K: half d, half dmin, 12 scale bytes, 128 bytes of 4-bit codes.
fn q4_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    let min = half_at(b, 2);
    let scales = &b[4..16];
    let qs = &b[16..144];
    for chunk in 0..4 {
        let (sc1, m1) = scale_min_k4(2 * chunk, scales);
        let (sc2, m2) = scale_min_k4(2 * chunk + 1, scales);
        let (d1, min1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, min2) = (d * f32::from(sc2), min * f32::from(m2));
        let q = &qs[32 * chunk..32 * chunk + 32];
        let out = &mut y[64 * chunk..64 * chunk + 64];
        for l in 0..32 {
            out[l] = d1 * f32::from(q[l] & 0xF) - min1;
            out[32 + l] = d2 * f32::from(q[l] >> 4) - min2;
        }
    }
}

/// block_q5_K: half d, half dmin, 12 scale bytes, 32 bytes of high bits, 128 bytes of low nibbles.
fn q5_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    let min = half_at(b, 2);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let ql = &b[48..176];
    for chunk in 0..4 {
        let (sc1, m1) = scale_min_k4(2 * chunk, scales);
        let (sc2, m2) = scale_min_k4(2 * chunk + 1, scales);
        let (d1, min1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, min2) = (d * f32::from(sc2), min * f32::from(m2));
        let (u1, u2) = (1u8 << (2 * chunk), 2u8 << (2 * chunk));
        let q = &ql[32 * chunk..32 * chunk + 32];
        let out = &mut y[64 * chunk..64 * chunk + 64];
        for l in 0..32 {
            let high1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let high2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[l] = d1 * f32::from((q[l] & 0xF) + high1) - min1;
            out[32 + l] = d2 * f32::from((q[l] >> 4) + high2) - min2;
        }
    }
}

/// Writes eight values `scale * grid[j] * sign[j]`, the grid magnitudes being the bytes of `grid`.
fn signed_grid(grid: u64, signs: u8, scale: f32, y: &mut [f32]) {
    let magnitudes = grid.to_le_bytes();
    for j in 0..8 {
        let sign = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
        y[j] = scale * f32::from(magnitudes[j]) * sign;
    }
}

/// block_iq2_xxs: half d, then per 32 elements four grid indices and a word of signs and scale.
fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    for ib32 in 0..8 {
        let base = 2 + 8 * ib32;
        let signs_scale = u32_at(b, base + 4);
        let db = d * (0.5 + (signs_scale >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[b[base + l] as usize];
            let signs = KSIGNS_IQ2XS[((signs_scale >> (7 * l)) & 127) as usize];
            signed_grid(grid, signs, db, &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
        }
    }
}

/// block_iq2_xs: half d, 32 words (9-bit grid index, 7-bit sign index), 8 scale bytes.
fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    for ib32 in 0..8 {
        let scales = b[66 + ib32];
        let db = [d * (0.5 + f32::from(scales & 0xF)) * 0.25, d * (0.5 + f32::from(scales >> 4)) * 0.25];
        for l in 0..4 {
            let q = u16_at(b, 2 + 2 * (4 * ib32 + l));
            let grid = IQ2XS_GRID[(q & 511) as usize];
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            signed_grid(grid, signs, db[l / 2], &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
        }
    }
}

/// block_iq2_s: half d, 32 index bytes, 32 sign bytes, 8 high-bit bytes, 8 scale bytes.
fn iq2_s(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib32 in 0..8 {
        let db = [d * (0.5 + f32::from(scales[ib32] & 0xF)) * 0.25, d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25];
        for l in 0..4 {
            let high = (u32::from(qh[ib32]) << (8 - 2 * l)) & 0x300;
            let grid = IQ2S_GRID[(u32::from(qs[4 * ib32 + l]) | high) as usize];
            signed_grid(grid, signs[4 * ib32 + l], db[l / 2], &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
        }
    }
}

/// block_iq1_m: 32 index bytes, 16 bytes of high bits and shifts, 8 bytes of scales.
fn iq1_m(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
    let scale_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    let d = f16::from_bits(scale_bits).to_f32();
    for ib in 0..8 {
        let word = sc[ib / 2] >> (6 * (ib % 2));
        let dl = [d * f32::from(2 * (word & 0x7) + 1), d * f32::from(2 * ((word >> 3) & 0x7) + 1)];
        let (h0, h1) = (u16::from(qh[2 * ib]), u16::from(qh[2 * ib + 1]));
        let idx = [
            u16::from(qs[4 * ib]) | ((h0 << 8) & 0x700),
            u16::from(qs[4 * ib + 1]) | ((h0 << 4) & 0x700),
            u16::from(qs[4 * ib + 2]) | ((h1 << 8) & 0x700),
            u16::from(qs[4 * ib + 3]) | ((h1 << 4) & 0x700),
        ];
        let negative = [h0 & 0x08 != 0, h0 & 0x80 != 0, h1 & 0x08 != 0, h1 & 0x80 != 0];
        for l in 0..4 {
            let delta = if negative[l] { -IQ1M_DELTA } else { IQ1M_DELTA };
            let grid = IQ1S_GRID[idx[l] as usize].to_le_bytes();
            let out = &mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8];
            for j in 0..8 {
                out[j] = dl[l / 2] * (f32::from(grid[j] as i8) + delta);
            }
        }
    }
}

/// block_iq4_nl: half d, then 16 bytes of 4-bit indices into a non-linear table.
fn iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = d * f32::from(KVALUES_IQ4NL[(q & 0xF) as usize]);
        y[16 + j] = d * f32::from(KVALUES_IQ4NL[(q >> 4) as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_round_trip_stays_within_half_a_step() {
        let values: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32 - 31.5) * 0.013).collect();
        let bytes = quantize_q8_0(&values);
        assert_eq!(bytes.len(), 68);
        let mut back = vec![0f32; 64];
        dequantize(GgmlType::Q8_0, &bytes, &mut back);
        for (block, out) in values.chunks(32).zip(back.chunks(32)) {
            let step = block.iter().fold(0f32, |m, &v| m.max(v.abs())) / 127.0;
            for (&v, &b) in block.iter().zip(out) {
                assert!((v - b).abs() <= step * 0.51 + 1e-6, "{v} came back as {b}");
            }
        }
    }

    #[test]
    fn q8_0_scales_int8_codes() {
        let mut block = vec![0u8; 34];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        block[2] = 4;
        block[3] = (-6i8) as u8;
        let mut out = [0.0f32; 32];
        dequantize(GgmlType::Q8_0, &block, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], -3.0);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn q4_k_first_sub_blocks_use_low_and_high_nibbles() {
        let mut block = vec![0u8; 144];
        block[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        block[4] = 3; // scale of sub-block 0
        block[8] = 1; // min of sub-block 0
        block[5] = 5; // scale of sub-block 1
        block[16] = 0x21; // element 0 = 1, element 32 = 2
        let mut out = [0.0f32; 256];
        dequantize(GgmlType::Q4K, &block, &mut out);
        assert_eq!(out[0], 3.0 * 1.0 - 2.0);
        assert_eq!(out[1], -2.0);
        assert_eq!(out[32], 5.0 * 2.0);
    }

    #[test]
    fn iq4_nl_reads_the_non_linear_table() {
        let mut block = vec![0u8; 18];
        block[..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        block[2] = 0xF0; // element 0 -> index 0, element 16 -> index 15
        let mut out = [0.0f32; 32];
        dequantize(GgmlType::Iq4Nl, &block, &mut out);
        assert_eq!(out[0], 2.0 * -127.0);
        assert_eq!(out[16], 2.0 * 113.0);
    }

    #[test]
    fn row_bytes_match_ggml_block_sizes() {
        assert_eq!(GgmlType::Iq1M.row_bytes(2048), 448);
        assert_eq!(GgmlType::Iq2Xxs.row_bytes(2048), 528);
        assert_eq!(GgmlType::Q4K.row_bytes(2048), 1152);
        assert_eq!(GgmlType::Iq4Nl.row_bytes(128), 72);
    }
}
