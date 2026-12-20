//! Lossless re-layout of GGUF matrices for the column kernels.
//!
//! A matrix is cut into groups of 32 output rows. For each group and each 256-weight
//! super-block, the 32 rows' blocks are stored word-interleaved: word `k` of the rows
//! `32 g .. 32 g + 31` lie side by side, so the 32 lanes of a SIMD group, one row each,
//! read 128 contiguous bytes per load. A 16-bit scale that would break the 4-byte
//! alignment of the codes goes to a separate plane.

use crate::domain::quant::quant_types::GgmlType;

/// The column layout of a format: how one of its 256-weight super-blocks splits into a leading 16-bit scale and
/// code words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnMatrix {
    format: GgmlType,
    words: usize,
    leading_scale: bool,
}

impl ColumnMatrix {
    /// The layout of `format`; `None` for a format the column kernels do not read.
    pub fn of(format: GgmlType) -> Option<Self> {
        let (words, leading_scale) = match format {
            GgmlType::Q4K => (36, false),
            GgmlType::Q5K => (44, false),
            GgmlType::Iq1M => (14, false),
            GgmlType::Iq2Xxs => (16, true),
            GgmlType::Iq2Xs => (18, true),
            GgmlType::Iq2S => (20, true),
            GgmlType::Q8_0 => (68, false),
            GgmlType::Bf16 => (128, false),
            GgmlType::F32 => (256, false),
            GgmlType::F16 | GgmlType::Iq4Nl => return None,
        };
        Some(Self { format, words, leading_scale })
    }

    /// Code words of one row and one super-block.
    pub fn words(self) -> usize {
        self.words
    }

    /// Whether each super-block leads with a 16-bit scale, stored in the separate plane.
    pub fn scaled(self) -> bool {
        self.leading_scale
    }

    /// The code words and the scales of `rows` rows of `in_dim` weights, the rows padded to a multiple of 32.
    pub fn planes(self, rows: usize, in_dim: usize) -> (usize, usize) {
        let padded = rows.next_multiple_of(32) * (in_dim / 256);
        (padded * self.words, if self.leading_scale { padded } else { 0 })
    }

    /// Re-lays `rows` rows of `in_dim` weights, `in_dim` a whole number of super-blocks, into `codes` and `scales`,
    /// sized for the rows padded to a multiple of 32. `row(r)` gives the stored bytes of row `r`. The padding rows
    /// are not written: the caller's slices start zeroed.
    pub fn repack<'b>(self, in_dim: usize, rows: usize, row: impl Fn(usize) -> &'b [u8], codes: &mut [u32], scales: &mut [u16]) {
        let blocks = in_dim / 256;
        let (elements, block_bytes) = self.format.block();
        let super_bytes = 256 / elements * block_bytes;
        let mut scratch = vec![0u8; self.words * 4];
        for r in 0..rows {
            let (g, lane) = (r / 32, r % 32);
            let bytes = row(r);
            for b in 0..blocks {
                let block = &bytes[b * super_bytes..(b + 1) * super_bytes];
                let body = if self.leading_scale {
                    scales[(g * blocks + b) * 32 + lane] = u16::from_le_bytes([block[0], block[1]]);
                    &block[2..]
                } else {
                    block
                };
                if self.format == GgmlType::Q8_0 {
                    // Eight 34-byte blocks: their eight scales first, then their codes.
                    for i in 0..8 {
                        scratch[2 * i..2 * i + 2].copy_from_slice(&body[34 * i..34 * i + 2]);
                        scratch[16 + 32 * i..48 + 32 * i].copy_from_slice(&body[34 * i + 2..34 * i + 34]);
                    }
                } else {
                    scratch.copy_from_slice(body);
                }
                let base = (g * blocks + b) * self.words * 32 + lane;
                for (k, word) in scratch.as_chunks::<4>().0.iter().enumerate() {
                    codes[base + k * 32] = u32::from_le_bytes(*word);
                }
            }
        }
    }
}
