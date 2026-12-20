use strum::EnumCount;

use crate::domain::kernel::kernel_format_types::ColumnFormat;
use crate::domain::kernel::kernel_format_types::ColumnRows;
use crate::domain::kernel::kernel_format_types::FragHalfFormat;

/// V1's lists of the formats with a fragment kernel, with a half-precision fragment kernel, and with stage expert
/// kernels (`src/engine/mod.rs:63`, `:94`, `:91`), by name.
const TILE_FORMATS: [&str; 5] = ["f32", "bf16", "q8_0", "q4_k", "q5_k"];
const HALF_TILE_FORMATS: [&str; 3] = ["q8_0", "q4_k", "q5_k"];
const STAGE_EXPERT_FORMATS: [&str; 4] = ["iq2_xxs", "iq2_xs", "iq2_s", "iq1_m"];

/// Every column format, in the order of its variants.
fn formats() -> Vec<ColumnFormat> {
    (0..ColumnFormat::COUNT).map_while(ColumnFormat::from_repr).collect()
}

/// The name that a format keeps among `listed`, when V1's list holds it.
fn kept(format: ColumnFormat, listed: &[&str]) -> Option<String> {
    let name = format.to_string();
    listed.contains(&name.as_str()).then_some(name)
}

#[test]
fn the_typed_conversions_keep_v1s_format_lists_and_the_names() {
    assert_eq!(formats().len(), 9);
    for format in formats() {
        assert_eq!(format.frag().map(|frag| frag.to_string()), kept(format, &TILE_FORMATS), "{format}");
        assert_eq!(format.frag_half().map(|half| half.to_string()), kept(format, &HALF_TILE_FORMATS), "{format}");
        assert_eq!(format.expert_half().map(|expert| expert.to_string()), kept(format, &STAGE_EXPERT_FORMATS), "{format}");
    }
}

#[test]
fn a_half_fragment_format_is_the_fragment_format_of_the_same_name() {
    for half in (0..FragHalfFormat::COUNT).map_while(FragHalfFormat::from_repr) {
        assert_eq!(half.frag().to_string(), half.to_string());
    }
}

#[test]
fn the_rows_of_a_column_kernel_are_v1s_next_power_of_two() {
    for rows in 1..=8_usize {
        let covering = ColumnRows::covering(rows);
        assert_eq!(covering.count(), rows.next_power_of_two());
        assert_eq!(covering.to_string(), format!("r{}", rows.next_power_of_two()));
    }
}

#[test]
fn a_column_or_glu_kernel_reads_exactly_1_2_4_or_8_rows() {
    for count in 0..=1024_usize {
        let held = [1, 2, 4, 8].contains(&count);
        let rows = ColumnRows::from_count(count).map(|rows| (rows.count(), rows.to_string()));
        assert_eq!(rows, held.then(|| (count, format!("r{count}"))), "{count}");
    }
}
