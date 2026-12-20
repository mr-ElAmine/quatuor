use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;

/// Repacks `rows` rows of `in_dim` weights of `format` read from `bytes`, into zeroed planes sized for 32-row groups.
fn repack(format: GgmlType, bytes: &[u8], rows: usize, in_dim: usize) -> (Vec<u32>, Vec<u16>) {
    let layout = ColumnMatrix::of(format).unwrap();
    let row = format.row_bytes(in_dim).unwrap();
    let (words, plane) = layout.planes(rows, in_dim);
    let (mut codes, mut scales) = (vec![0u32; words], vec![0u16; plane]);
    layout.repack(in_dim, rows, |r| &bytes[r * row..(r + 1) * row], &mut codes, &mut scales);
    (codes, scales)
}

#[test]
fn q4_k_words_interleave_by_row() {
    let rows = 33;
    let in_dim = 512;
    let bytes: Vec<u8> = (0..rows * GgmlType::Q4K.row_bytes(in_dim).unwrap()).map(|i| (i % 251) as u8).collect();
    let (codes, scales) = repack(GgmlType::Q4K, &bytes, rows, in_dim);
    assert_eq!((codes.len(), scales.len()), (64 * 2 * 36, 0));
    // Row 1, super-block 1, word 2 sits at group 0, lane 1.
    let start = GgmlType::Q4K.row_bytes(in_dim).unwrap() + 144 + 8;
    let expected = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
    // Index ((group * blocks + block) * words + word) * 32 + lane, with group 0, block 1, word 2, lane 1.
    assert_eq!(codes[(36 + 2) * 32 + 1], expected);
    // Padded rows stay zero: row 63 is lane 31 of group 1.
    assert_eq!(codes[(3 * 36) * 32 + 31], 0);
}

#[test]
fn a_leading_scale_goes_to_the_scale_plane() {
    let in_dim = 256;
    let bytes: Vec<u8> = (0..2 * GgmlType::Iq2Xxs.row_bytes(in_dim).unwrap()).map(|i| (i % 253) as u8).collect();
    let (codes, scales) = repack(GgmlType::Iq2Xxs, &bytes, 2, in_dim);
    assert_eq!(scales[..3], [u16::from_le_bytes([0, 1]), u16::from_le_bytes([66, 67]), 0]);
    assert_eq!(codes[32 + 1], u32::from_le_bytes([66 + 6, 66 + 7, 66 + 8, 66 + 9]));
}

#[test]
fn q8_0_puts_the_eight_scales_before_the_codes() {
    let bytes: Vec<u8> = (0..GgmlType::Q8_0.row_bytes(256).unwrap()).map(|i| (i % 255) as u8).collect();
    let (codes, _) = repack(GgmlType::Q8_0, &bytes, 1, 256);
    // Word 0 holds the scales of blocks 0 and 1, word 4 the first codes of block 0.
    assert_eq!(codes[0], u32::from_le_bytes([0, 1, 34, 35]));
    assert_eq!(codes[4 * 32], u32::from_le_bytes([2, 3, 4, 5]));
}

#[test]
fn formats_without_column_kernels_have_no_layout() {
    assert_eq!((ColumnMatrix::of(GgmlType::F16), ColumnMatrix::of(GgmlType::Iq4Nl)), (None, None));
}

#[test]
fn every_format_with_a_column_layout_has_its_kernel_name() {
    let formats: Vec<GgmlType> = (0..64).filter_map(GgmlType::from_id).collect();
    let mut laid = 0;
    for format in formats {
        if let Some(layout) = ColumnMatrix::of(format) {
            assert_eq!(Some(layout.kernel().to_string()), format.linear_format().map(|value| value.to_string()), "{}", format.name());
            laid += 1;
        }
    }
    assert_eq!(laid, 9);
}
