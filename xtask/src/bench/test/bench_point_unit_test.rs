use crate::bench::bench_point_types::BenchComparison;
use crate::bench::bench_point_types::BenchPoint;
use crate::bench::bench_point_types::BenchSide;

/// A journal line of `bench --draft`, with V1's fields (only the read ones matter).
pub(super) fn line(streams: usize, tokens_per_second: f64) -> String {
    format!(
        "{{\"unix_time\":1797650718,\"experiment\":\"bench-speculative\",\"result\":{{\"streams\":{streams},\"half_experts\":true,\"threshold\":0.7,\"cycles\":50,\"tokens_per_stream\":256,\"tokens_per_stream_cycle\":3.5,\"rows_per_stream_cycle\":4.0,\"total_tokens_per_second\":{tokens_per_second},\"stream_tokens_per_second\":1.0,\"verify_milliseconds\":10.5,\"verify_gpu_milliseconds\":9.5,\"verify_inputs_milliseconds\":0.5,\"commit_milliseconds\":1.0}}}}"
    )
}

/// One point per throughput, at one stream count.
fn points(streams: usize, values: &[f64]) -> Vec<BenchPoint> {
    let text: Vec<String> = values.iter().map(|value| line(streams, *value)).collect();
    BenchPoint::parse_journal(&text.join("\n")).unwrap()
}

#[test]
fn the_journal_gives_one_point_per_line_in_order() {
    let text = format!("{}\n{}\n", line(1, 112.25), line(8, 195.5));
    let parsed = BenchPoint::parse_journal(&text).unwrap();
    let read: Vec<(usize, f64)> = parsed.iter().map(|point| (point.streams(), point.tokens_per_second())).collect();
    assert_eq!(read, [(1, 112.25), (8, 195.5)]);
}

#[test]
fn a_line_of_another_experiment_is_refused() {
    let text = line(1, 100.0).replace("bench-speculative", "bench");
    assert!(BenchPoint::parse_journal(&text).is_err());
}

#[test]
fn a_line_without_the_throughput_is_refused() {
    let text = line(1, 100.0).replace("total_tokens_per_second", "other");
    assert!(BenchPoint::parse_journal(&text).is_err());
}

#[test]
fn the_median_of_an_odd_count_is_the_middle_value() {
    assert!((BenchSide::median(&[3.0, 1.0, 2.0]) - 2.0).abs() < f64::EPSILON);
}

#[test]
fn the_median_of_an_even_count_is_the_mean_of_the_middle_values() {
    assert!((BenchSide::median(&[4.0, 1.0, 3.0, 2.0]) - 2.5).abs() < f64::EPSILON);
}

#[test]
fn the_ratio_is_b_median_over_a_median() {
    let comparison = BenchComparison::new(8, &points(8, &[200.0, 190.0, 210.0]), &points(8, &[201.0, 199.0, 180.0]));
    assert!((comparison.ratio() - 199.0 / 200.0).abs() < 1e-12);
    assert!(comparison.passes());
}

#[test]
fn a_ratio_below_the_limit_fails() {
    let comparison = BenchComparison::new(1, &points(1, &[100.0, 100.0, 100.0]), &points(1, &[98.9, 98.9, 98.9]));
    assert!(!comparison.passes());
}

#[test]
fn the_limit_itself_passes() {
    let comparison = BenchComparison::new(1, &points(1, &[100.0]), &points(1, &[99.0]));
    assert!(comparison.passes());
}

#[test]
fn a_ratio_within_one_percent_of_the_limit_is_close() {
    let close = |b: f64| BenchComparison::new(1, &points(1, &[100.0]), &points(1, &[b])).close();
    assert_eq!([close(97.9), close(98.0), close(99.0), close(100.0), close(100.1)], [false, true, true, true, false]);
}

#[test]
fn a_row_shows_the_medians_the_ratio_and_the_verdict() {
    let comparison = BenchComparison::new(8, &points(8, &[200.0]), &points(8, &[150.0]));
    assert_eq!(
        comparison.row(),
        "      8     200.00     150.00   0.7500    0.7500         10.50         10.50       9.50       9.50          0.50          0.50  FAIL"
    );
    assert_eq!(comparison.row().len(), BenchComparison::HEADER.len() - "verdict".len() + "FAIL".len());
}

#[test]
fn the_pair_ratios_follow_the_pairs_and_their_median_shows_beside_the_ratio_of_the_medians() {
    let (a, b) = (points(1, &[100.0, 200.0]), points(1, &[110.0, 190.0]));
    let ratios = BenchComparison::pair_ratios(&a, &b);
    assert_eq!(ratios.len(), 2);
    assert!((ratios[0] - 1.1).abs() < 1e-12 && (ratios[1] - 0.95).abs() < 1e-12, "{ratios:?}");
    // The medians are equal (150 and 150), so the verdict's ratio is 1; the pairs' median is 1.025.
    let comparison = BenchComparison::new(1, &a, &b);
    assert!((comparison.ratio() - 1.0).abs() < 1e-12);
    let row = comparison.row();
    assert!(row.starts_with("      1     150.00     150.00   1.0000    1.0250 "), "{row}");
}
