//! Lossless re-layout of GGUF matrices for the column kernels.
//!
//! A matrix is cut into groups of 32 output rows. For each group and each 256-weight
//! super-block, the 32 rows' blocks are stored word-interleaved: word `k` of the rows
//! `32 g .. 32 g + 31` lie side by side, so the 32 lanes of a SIMD group, one row each,
//! read 128 contiguous bytes per load. A 16-bit scale that would break the 4-byte
//! alignment of the codes goes to a separate plane.

use anyhow::{Result, bail, ensure};

use super::quant::GgmlType;

/// A matrix in the column layout.
pub struct ColumnMatrix {
    /// Output rows, padded with zero rows to a multiple of 32.
    pub out_dim: usize,
    pub codes: Vec<u32>,
    /// One 16-bit scale per super-block and row, for the formats that lead with one.
    pub meta: Vec<u16>,
}

/// How a 256-weight super-block of `format` splits into a leading 16-bit scale and code words.
pub fn shape(format: GgmlType) -> Result<(usize, bool)> {
    Ok(match format {
        GgmlType::Q4K => (36, false),
        GgmlType::Q5K => (44, false),
        GgmlType::Iq1M => (14, false),
        GgmlType::Iq2Xxs => (16, true),
        GgmlType::Iq2Xs => (18, true),
        GgmlType::Iq2S => (20, true),
        GgmlType::Q8_0 => (68, false),
        GgmlType::Bf16 => (128, false),
        GgmlType::F32 => (256, false),
        other => bail!("no column layout for {}", other.name()),
    })
}

/// Re-lays `rows` rows of `in_dim` weights stored as `format` in `bytes`.
pub fn column(format: GgmlType, bytes: &[u8], rows: usize, in_dim: usize) -> Result<ColumnMatrix> {
    ensure!(in_dim.is_multiple_of(256), "the input dimension must hold whole 256-weight super-blocks");
    ensure!(bytes.len() == rows * format.row_bytes(in_dim), "byte count of the matrix");
    let (words, leading_scale) = shape(format)?;
    let blocks = in_dim / 256;
    let super_bytes = format.row_bytes(256);
    let out_dim = rows.next_multiple_of(32);
    let groups = out_dim / 32;
    let mut codes = vec![0u32; groups * blocks * words * 32];
    let mut meta = if leading_scale { vec![0u16; groups * blocks * 32] } else { Vec::new() };
    let mut scratch = vec![0u8; words * 4];
    for row in 0..rows {
        let (g, lane) = (row / 32, row % 32);
        for b in 0..blocks {
            let start = row * blocks * super_bytes + b * super_bytes;
            let block = &bytes[start..start + super_bytes];
            let body = if leading_scale {
                meta[(g * blocks + b) * 32 + lane] = u16::from_le_bytes([block[0], block[1]]);
                &block[2..]
            } else {
                block
            };
            if format == GgmlType::Q8_0 {
                // Eight 34-byte blocks: their eight scales first, then their codes.
                for i in 0..8 {
                    scratch[2 * i..2 * i + 2].copy_from_slice(&body[34 * i..34 * i + 2]);
                    scratch[16 + 32 * i..48 + 32 * i].copy_from_slice(&body[34 * i + 2..34 * i + 34]);
                }
            } else {
                scratch.copy_from_slice(body);
            }
            let base = (g * blocks + b) * words * 32 + lane;
            for k in 0..words {
                codes[base + k * 32] = u32::from_le_bytes(scratch[4 * k..4 * k + 4].try_into()?);
            }
        }
    }
    Ok(ColumnMatrix { out_dim, codes, meta })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_words_interleave_by_row() {
        let rows = 33;
        let in_dim = 512;
        let bytes: Vec<u8> = (0..rows * GgmlType::Q4K.row_bytes(in_dim)).map(|i| (i % 251) as u8).collect();
        let m = column(GgmlType::Q4K, &bytes, rows, in_dim).unwrap();
        assert_eq!(m.out_dim, 64);
        // Row 1, super-block 1, word 2 sits at group 0, lane 1.
        let start = GgmlType::Q4K.row_bytes(in_dim) + 144 + 8;
        let expected = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
        // Index ((group * blocks + block) * words + word) * 32 + lane, with group 0, block 1, word 2, lane 1.
        assert_eq!(m.codes[(36 + 2) * 32 + 1], expected);
        // Padded rows stay zero: row 63 is lane 31 of group 1.
        assert_eq!(m.codes[(3 * 36) * 32 + 31], 0);
    }
}
