use half::f16;

use crate::domain::quant::quant_types::GgmlType;

#[test]
fn q8_0_round_trip_stays_within_half_a_step() {
    let values: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32 - 31.5) * 0.013).collect();
    let bytes = GgmlType::quantize_q8_0(&values);
    assert_eq!(bytes.len(), 68);
    let mut back = vec![0f32; 64];
    GgmlType::Q8_0.dequantize(&bytes, &mut back);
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
    GgmlType::Q8_0.dequantize(&block, &mut out);
    assert_eq!(out[0], 2.0);
    assert_eq!(out[1], -3.0);
    assert_eq!(out[2], 0.0);
}

#[test]
fn q4_k_first_sub_blocks_use_low_and_high_nibbles() {
    let mut block = vec![0u8; 144];
    block[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    block[2..4].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
    // The scale of sub-block 0, its min, then the scale of sub-block 1.
    block[4] = 3;
    block[8] = 1;
    block[5] = 5;
    // Element 0 is 1 and element 32 is 2.
    block[16] = 0x21;
    let mut out = [0.0f32; 256];
    GgmlType::Q4K.dequantize(&block, &mut out);
    assert_eq!(out[0], 3.0 * 1.0 - 2.0);
    assert_eq!(out[1], -2.0);
    assert_eq!(out[32], 5.0 * 2.0);
}

#[test]
fn iq4_nl_reads_the_non_linear_table() {
    let mut block = vec![0u8; 18];
    block[..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
    // Element 0 takes index 0, element 16 index 15.
    block[2] = 0xF0;
    let mut out = [0.0f32; 32];
    GgmlType::Iq4Nl.dequantize(&block, &mut out);
    assert_eq!(out[0], 2.0 * -127.0);
    assert_eq!(out[16], 2.0 * 113.0);
}

#[test]
fn row_bytes_match_ggml_block_sizes() {
    assert_eq!(GgmlType::Iq1M.row_bytes(2048), Some(448));
    assert_eq!(GgmlType::Iq2Xxs.row_bytes(2048), Some(528));
    assert_eq!(GgmlType::Q4K.row_bytes(2048), Some(1152));
    assert_eq!(GgmlType::Iq4Nl.row_bytes(128), Some(72));
}

#[test]
fn a_row_of_part_of_a_block_has_no_byte_count() {
    assert_eq!(GgmlType::Q4K.row_bytes(300), None);
}

#[test]
fn every_type_number_reads_back_as_its_type() {
    let ids: Vec<Option<&str>> = [0, 1, 8, 12, 13, 16, 17, 20, 22, 29, 30, 2].into_iter().map(|id| GgmlType::from_id(id).map(GgmlType::name)).collect();
    let names = ["F32", "F16", "Q8_0", "Q4_K", "Q5_K", "IQ2_XXS", "IQ2_XS", "IQ4_NL", "IQ2_S", "IQ1_M", "BF16"];
    assert_eq!(ids, names.into_iter().map(Some).chain([None]).collect::<Vec<_>>());
}

#[test]
fn half_floats_round_and_widen_by_their_bits() {
    assert_eq!(GgmlType::quantize_bf16(1.0), 0x3F80);
    // 1 + 2^-8 lies halfway between two bf16 values: it rounds to the even one, 1.
    assert_eq!(GgmlType::quantize_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
    assert_eq!(GgmlType::quantize_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
    assert_eq!(GgmlType::dequantize_bf16(0x3F81), 1.007_812_5);
    assert_eq!(GgmlType::dequantize_f16(0x3C00), 1.0);
    assert_eq!(GgmlType::dequantize_f16(0xC000), -2.0);
}
