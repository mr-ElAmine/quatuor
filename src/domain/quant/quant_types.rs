//! Exact CPU dequantization of the GGUF tensor types this model uses.
//!
//! The arithmetic follows ggml's `dequantize_row_*` (ggml-quants.c; MIT licence, Copyright (c) 2023-2026 The ggml authors; see `THIRD_PARTY_NOTICES.md`) operation
//! for operation, so the values are bit-identical to llama.cpp's CPU reference.

use half::bf16;
use half::f16;

use crate::domain::kernel::lab_kernel_types::LinearFormat;
use crate::domain::quant::quant_tables_constants::IQ1S_GRID;
use crate::domain::quant::quant_tables_constants::IQ2S_GRID;
use crate::domain::quant::quant_tables_constants::IQ2XS_GRID;
use crate::domain::quant::quant_tables_constants::IQ2XXS_GRID;
use crate::domain::quant::quant_tables_constants::KMASK_IQ2XS;
use crate::domain::quant::quant_tables_constants::KSIGNS_IQ2XS;
use crate::domain::quant::quant_tables_constants::KVALUES_IQ4NL;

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
    /// The offset added to each grid value of an `IQ1_M` weight, with the sign of its delta bit.
    const IQ1M_DELTA: f32 = 0.125;

    /// The type of a GGML type number; `None` for a type this model does not use.
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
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
            _ => return None,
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

    /// Stored bytes of a row of `len` elements; `None` when the row does not hold whole quantization blocks.
    pub const fn row_bytes(self, len: usize) -> Option<usize> {
        let (elements, bytes) = self.block();
        if len.is_multiple_of(elements) { Some(len / elements * bytes) } else { None }
    }

    /// The linear kernel format of the weights, when one exists.
    pub const fn linear_format(self) -> Option<LinearFormat> {
        Some(match self {
            Self::F32 => LinearFormat::F32,
            Self::Bf16 => LinearFormat::Bf16,
            Self::Q8_0 => LinearFormat::Q8_0,
            Self::Q4K => LinearFormat::Q4K,
            Self::Q5K => LinearFormat::Q5K,
            Self::Iq2Xxs => LinearFormat::Iq2Xxs,
            Self::Iq2Xs => LinearFormat::Iq2Xs,
            Self::Iq2S => LinearFormat::Iq2S,
            Self::Iq1M => LinearFormat::Iq1M,
            Self::Iq4Nl => LinearFormat::Iq4Nl,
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

    /// Dequantizes the blocks of `bytes` into `out`, one block of `out` per stored block. The caller gives whole
    /// blocks on both sides, as many as `row_bytes` says; a surplus on either side is left alone.
    pub fn dequantize(self, bytes: &[u8], out: &mut [f32]) {
        let (elements, block_bytes) = self.block();
        let blocks = bytes.chunks_exact(block_bytes).zip(out.chunks_exact_mut(elements));
        match self {
            Self::F32 => {
                for (b, y) in blocks {
                    y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            Self::F16 => {
                for (b, y) in blocks {
                    y[0] = f16::from_le_bytes([b[0], b[1]]).to_f32();
                }
            }
            Self::Bf16 => {
                for (b, y) in blocks {
                    y[0] = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                }
            }
            Self::Q8_0 => blocks.for_each(|(b, y)| Self::q8_0(b, y)),
            Self::Q4K => blocks.for_each(|(b, y)| Self::q4_k(b, y)),
            Self::Q5K => blocks.for_each(|(b, y)| Self::q5_k(b, y)),
            Self::Iq2Xxs => blocks.for_each(|(b, y)| Self::iq2_xxs(b, y)),
            Self::Iq2Xs => blocks.for_each(|(b, y)| Self::iq2_xs(b, y)),
            Self::Iq2S => blocks.for_each(|(b, y)| Self::iq2_s(b, y)),
            Self::Iq1M => blocks.for_each(|(b, y)| Self::iq1_m(b, y)),
            Self::Iq4Nl => blocks.for_each(|(b, y)| Self::iq4_nl(b, y)),
        }
    }

    /// `values` as `Q8_0` blocks (ggml `quantize_row_q8_0_ref`): per 32 values, d = max |x| / 127 as a half, then
    /// round(x / d) as int8. Only whole blocks of 32 values are quantized.
    pub fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
        let (blocks, _) = values.as_chunks::<32>();
        let mut out = Vec::with_capacity(blocks.len() * 34);
        for block in blocks {
            let most = block.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let d = most / 127.0;
            let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
            out.extend(block.iter().map(|&v| (v * inverse).round() as i8 as u8));
        }
        out
    }

    /// `value` rounded to the nearest bf16, by its bits: the form of the indexer kernels' keys and queries.
    pub fn quantize_bf16(value: f32) -> u16 {
        bf16::from_f32(value).to_bits()
    }

    /// The bf16 of bits `bits`, widened.
    pub fn dequantize_bf16(bits: u16) -> f32 {
        bf16::from_bits(bits).to_f32()
    }

    /// The half of bits `bits`, widened.
    pub fn dequantize_f16(bits: u16) -> f32 {
        f16::from_bits(bits).to_f32()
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

    /// `block_q8_0`: half d, then 32 int8.
    fn q8_0(b: &[u8], y: &mut [f32]) {
        let d = Self::half_at(b, 0);
        for (out, &q) in y.iter_mut().zip(&b[2..34]) {
            *out = f32::from(q as i8) * d;
        }
    }

    /// The 6-bit scale and min of sub-block `j` of a K-quant block (ggml `get_scale_min_k4`).
    fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
        if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) }
    }

    /// The scale and the min of the two 32-value halves of chunk `chunk` of a K-quant block: `d × scale` and
    /// `dmin × min`, from the half d and dmin and the 12 scale bytes that start the block.
    fn k_chunk(b: &[u8], chunk: usize) -> [(f32, f32); 2] {
        let (d, min) = (Self::half_at(b, 0), Self::half_at(b, 2));
        [2 * chunk, 2 * chunk + 1].map(|j| {
            let (scale, offset) = Self::scale_min_k4(j, &b[4..16]);
            (d * f32::from(scale), min * f32::from(offset))
        })
    }

    /// `block_q4_K`: half d, half dmin, 12 scale bytes, 128 bytes of 4-bit codes.
    fn q4_k(b: &[u8], y: &mut [f32]) {
        let qs = &b[16..144];
        for chunk in 0..4 {
            let [(d1, min1), (d2, min2)] = Self::k_chunk(b, chunk);
            let q = &qs[32 * chunk..32 * chunk + 32];
            let (low, high) = y[64 * chunk..64 * chunk + 64].split_at_mut(32);
            for ((first, second), &code) in low.iter_mut().zip(high.iter_mut()).zip(q) {
                *first = d1 * f32::from(code & 0xF) - min1;
                *second = d2 * f32::from(code >> 4) - min2;
            }
        }
    }

    /// `block_q5_K`: half d, half dmin, 12 scale bytes, 32 bytes of high bits, 128 bytes of low nibbles.
    fn q5_k(b: &[u8], y: &mut [f32]) {
        let (qh, ql) = (&b[16..48], &b[48..176]);
        for chunk in 0..4 {
            let [(d1, min1), (d2, min2)] = Self::k_chunk(b, chunk);
            let (u1, u2) = (1u8 << (2 * chunk), 2u8 << (2 * chunk));
            let (low, high) = y[64 * chunk..64 * chunk + 64].split_at_mut(32);
            for (((first, second), &code), &bits) in low.iter_mut().zip(high.iter_mut()).zip(&ql[32 * chunk..32 * chunk + 32]).zip(qh) {
                let high1 = if bits & u1 != 0 { 16 } else { 0 };
                let high2 = if bits & u2 != 0 { 16 } else { 0 };
                *first = d1 * f32::from((code & 0xF) + high1) - min1;
                *second = d2 * f32::from((code >> 4) + high2) - min2;
            }
        }
    }

    /// Writes eight values `scale * grid[j] * sign[j]`, the grid magnitudes being the bytes of `grid`.
    fn signed_grid(grid: u64, signs: u8, scale: f32, y: &mut [f32]) {
        let magnitudes = grid.to_le_bytes();
        for ((out, &magnitude), &mask) in y.iter_mut().zip(&magnitudes).zip(&KMASK_IQ2XS) {
            let sign = if signs & mask != 0 { -1.0 } else { 1.0 };
            *out = scale * f32::from(magnitude) * sign;
        }
    }

    /// `block_iq2_xxs`: half d, then per 32 elements four grid indices and a word of signs and scale.
    fn iq2_xxs(b: &[u8], y: &mut [f32]) {
        let d = Self::half_at(b, 0);
        for ib32 in 0..8 {
            let base = 2 + 8 * ib32;
            let signs_scale = Self::u32_at(b, base + 4);
            let db = d * (0.5 + (signs_scale >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[b[base + l] as usize];
                let signs = KSIGNS_IQ2XS[((signs_scale >> (7 * l)) & 127) as usize];
                Self::signed_grid(grid, signs, db, &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
            }
        }
    }

    /// `block_iq2_xs`: half d, 32 words (9-bit grid index, 7-bit sign index), 8 scale bytes.
    fn iq2_xs(b: &[u8], y: &mut [f32]) {
        let d = Self::half_at(b, 0);
        for ib32 in 0..8 {
            let scales = b[66 + ib32];
            let db = [d * (0.5 + f32::from(scales & 0xF)) * 0.25, d * (0.5 + f32::from(scales >> 4)) * 0.25];
            for l in 0..4 {
                let q = Self::u16_at(b, 2 + 2 * (4 * ib32 + l));
                let grid = IQ2XS_GRID[(q & 511) as usize];
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                Self::signed_grid(grid, signs, db[l / 2], &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
            }
        }
    }

    /// `block_iq2_s`: half d, 32 index bytes, 32 sign bytes, 8 high-bit bytes, 8 scale bytes.
    fn iq2_s(b: &[u8], y: &mut [f32]) {
        let d = Self::half_at(b, 0);
        let qs = &b[2..34];
        let signs = &b[34..66];
        let qh = &b[66..74];
        let scales = &b[74..82];
        for ib32 in 0..8 {
            let db = [d * (0.5 + f32::from(scales[ib32] & 0xF)) * 0.25, d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25];
            for l in 0..4 {
                let high = (u32::from(qh[ib32]) << (8 - 2 * l)) & 0x300;
                let grid = IQ2S_GRID[(u32::from(qs[4 * ib32 + l]) | high) as usize];
                Self::signed_grid(grid, signs[4 * ib32 + l], db[l / 2], &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
            }
        }
    }

    /// `block_iq1_m`: 32 index bytes, 16 bytes of high bits and shifts, 8 bytes of scales.
    fn iq1_m(b: &[u8], y: &mut [f32]) {
        let qs = &b[0..32];
        let qh = &b[32..48];
        let sc = [Self::u16_at(b, 48), Self::u16_at(b, 50), Self::u16_at(b, 52), Self::u16_at(b, 54)];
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
                let delta = if negative[l] { -Self::IQ1M_DELTA } else { Self::IQ1M_DELTA };
                let grid = IQ1S_GRID[idx[l] as usize].to_le_bytes();
                for (out, &value) in y[32 * ib + 8 * l..32 * ib + 8 * l + 8].iter_mut().zip(&grid) {
                    *out = dl[l / 2] * (f32::from(value as i8) + delta);
                }
            }
        }
    }

    /// `block_iq4_nl`: half d, then 16 bytes of 4-bit indices into a non-linear table.
    fn iq4_nl(b: &[u8], y: &mut [f32]) {
        let d = Self::half_at(b, 0);
        let (low, high) = y.split_at_mut(16);
        for ((first, second), &q) in low.iter_mut().zip(high.iter_mut()).zip(&b[2..18]) {
            *first = d * f32::from(KVALUES_IQ4NL[(q & 0xF) as usize]);
            *second = d * f32::from(KVALUES_IQ4NL[(q >> 4) as usize]);
        }
    }
}
