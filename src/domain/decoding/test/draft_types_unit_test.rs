use crate::domain::decoding::decoding_constants::MAX_BLOCKS;
use crate::domain::decoding::draft_types::{DraftSnapshot, Proposal};
use crate::domain::kernel::kernel_abi_types::D_BLOCK;

#[test]
fn shared_prefixes_and_local_marks_cover_every_live_row_that_can_change() {
    for capacity in 1..=8_usize {
        for context in capacity..=4 * capacity {
            for filled in 0..=context {
                for shared in [false, true] {
                    let mark = DraftSnapshot::new(filled, capacity, context, shared);
                    let rows: Vec<_> = mark.parts(0, 1, capacity, 1).flatten().collect();
                    let live = filled.saturating_sub(capacity)..filled;
                    let expected: Vec<_> = live.map(|t| t % capacity).filter(|&row| shared || (filled..context).any(|t| t % capacity == row)).collect();
                    assert_eq!(rows, expected);
                    let other: Vec<_> = mark.parts(1, 2, capacity, 3).flatten().collect();
                    let mut values = Vec::new();
                    for layer in 2..4 {
                        for &position in &expected {
                            let at = (layer * capacity + position) * 3;
                            values.extend(at..at + 3);
                        }
                    }
                    assert_eq!(other, values);
                }
            }
        }
    }
}

#[test]
fn the_threshold_changes_at_eight_streams() {
    for streams in 1..=MAX_BLOCKS {
        let expected = if streams <= 7 { 0.6_f32 } else { 0.7_f32 };
        assert_eq!(Proposal::default_threshold(streams).to_bits(), expected.to_bits());
    }
}

#[test]
fn the_budget_includes_equality_and_stops_at_the_first_smaller_product() {
    let mut probabilities = [1.0; D_BLOCK - 1];
    probabilities[..4].copy_from_slice(&[0.5, 0.5, 0.5, 0.0]);
    let path = Proposal::new(&[42], &[0; D_BLOCK - 1], &probabilities);
    assert_eq!(path.budget(0.6), 0);
    assert_eq!(path.budget(0.5), 1);
    assert_eq!(path.budget(0.25), 2);
    assert_eq!(path.budget(0.125), 3);
    assert_eq!(path.budget(0.0), D_BLOCK - 1);
}
