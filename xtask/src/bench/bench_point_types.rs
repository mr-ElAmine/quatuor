use serde::Deserialize;
use serde::Serialize;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;

/// One stream count's measure: the `result` of a `bench-speculative` line of the bench journal.
#[derive(Clone, Copy, Deserialize)]
pub struct BenchPoint {
    streams: usize,
    #[serde(flatten)]
    pub(super) work: BenchWork,
    total_tokens_per_second: f64,
    verify_milliseconds: f64,
    verify_gpu_milliseconds: f64,
    verify_inputs_milliseconds: f64,
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
pub(super) struct BenchWork {
    pub(super) cycles: u64,
    pub(super) tokens_per_stream: usize,
    pub(super) tokens_per_stream_cycle: f64,
    pub(super) rows_per_stream_cycle: f64,
    pub(super) threshold: f64,
}

/// A line of the bench journal; `bench --draft` writes one per stream count.
#[derive(Deserialize)]
struct JournalLine {
    experiment: String,
    result: BenchPoint,
}

/// One binary's runs at one stream count: each run's throughput, and the median of each measure.
#[derive(Serialize)]
pub struct BenchSide {
    tokens_per_second: Vec<f64>,
    median_tokens_per_second: f64,
    median_verify_milliseconds: f64,
    median_verify_gpu_milliseconds: f64,
    median_verify_inputs_milliseconds: f64,
}

/// Both binaries at one stream count, with the G6 verdict: median(B) ≥ 0.99 × median(A).
#[derive(Serialize)]
pub struct BenchComparison {
    streams: usize,
    a: BenchSide,
    b: BenchSide,
    ratio: f64,
    /// B's throughput over A's in each pair, in the order of the pairs.
    pair_ratios: Vec<f64>,
    /// The median of `pair_ratios`, shown beside the verdict, which reads `ratio`.
    median_pair_ratio: f64,
    pass: bool,
}

impl BenchPoint {
    /// The experiment name of the speculative bench lines.
    const EXPERIMENT: &str = "bench-speculative";

    /// The points of a bench journal, in the order of its lines.
    pub fn parse_journal(text: &str) -> Result<Vec<Self>, CheckError> {
        let mut points = Vec::new();
        for line in text.lines().filter(|line| !line.is_empty()) {
            let parsed: JournalLine = serde_json::from_str(line).or_fail(|| format!("unreadable bench journal line `{line}`"))?;
            if parsed.experiment != Self::EXPERIMENT {
                return Err(CheckError::new(format!("bench journal line of experiment `{}`, expected `{}`", parsed.experiment, Self::EXPERIMENT)));
            }
            points.push(parsed.result);
        }
        Ok(points)
    }

    pub fn streams(&self) -> usize {
        self.streams
    }

    pub fn tokens_per_second(&self) -> f64 {
        self.total_tokens_per_second
    }
}

impl BenchSide {
    pub fn new(points: &[BenchPoint]) -> Self {
        let median = |measure: fn(&BenchPoint) -> f64| Self::median(&points.iter().map(measure).collect::<Vec<f64>>());
        Self {
            tokens_per_second: points.iter().map(BenchPoint::tokens_per_second).collect(),
            median_tokens_per_second: median(BenchPoint::tokens_per_second),
            median_verify_milliseconds: median(|point| point.verify_milliseconds),
            median_verify_gpu_milliseconds: median(|point| point.verify_gpu_milliseconds),
            median_verify_inputs_milliseconds: median(|point| point.verify_inputs_milliseconds),
        }
    }

    /// The middle value, or the mean of the two middle values of an even count; zero for no value.
    pub fn median(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        match sorted.len() {
            0 => 0.0,
            count if count % 2 == 0 => f64::midpoint(sorted[middle - 1], sorted[middle]),
            _ => sorted[middle],
        }
    }

    pub fn median_tokens_per_second(&self) -> f64 {
        self.median_tokens_per_second
    }
}

impl BenchComparison {
    /// The lowest ratio of B's median throughput to A's that passes G6.
    pub const LIMIT: f64 = 0.99;

    /// A ratio this close to the limit asks for more pairs.
    pub const MARGIN: f64 = 0.01;

    /// The header of the table that `row` fills.
    pub const HEADER: &str =
        "streams    A tok/s    B tok/s      B/A pairs B/A   A verify ms   B verify ms   A gpu ms   B gpu ms   A inputs ms   B inputs ms  verdict";

    /// `a` and `b` hold the points of the same pairs, in the same order.
    pub fn new(streams: usize, a: &[BenchPoint], b: &[BenchPoint]) -> Self {
        let pair_ratios = Self::pair_ratios(a, b);
        let median_pair_ratio = BenchSide::median(&pair_ratios);
        let (a, b) = (BenchSide::new(a), BenchSide::new(b));
        let ratio = b.median_tokens_per_second() / a.median_tokens_per_second();
        Self { streams, a, b, ratio, pair_ratios, median_pair_ratio, pass: ratio >= Self::LIMIT }
    }

    /// B's throughput over A's, point by point: per pair at one stream count, or per stream count in one pair.
    pub fn pair_ratios(a: &[BenchPoint], b: &[BenchPoint]) -> Vec<f64> {
        a.iter().zip(b).map(|(a, b)| b.tokens_per_second() / a.tokens_per_second()).collect()
    }

    pub fn streams(&self) -> usize {
        self.streams
    }

    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    pub fn passes(&self) -> bool {
        self.pass
    }

    /// Whether the ratio lies within `MARGIN` of `LIMIT`, so that one more run could change the verdict.
    pub fn close(&self) -> bool {
        Self::near_limit(self.ratio, Self::LIMIT)
    }

    pub fn near_limit(ratio: f64, limit: f64) -> bool {
        (limit - Self::MARGIN..=limit + Self::MARGIN).contains(&ratio)
    }

    /// One line of the table: the medians of both binaries, the ratio, the median of the pair ratios and the verdict.
    pub fn row(&self) -> String {
        let (a, b) = (&self.a, &self.b);
        format!(
            "{:>7} {:>10.2} {:>10.2} {:>8.4} {:>9.4} {:>13.2} {:>13.2} {:>10.2} {:>10.2} {:>13.2} {:>13.2}  {}",
            self.streams,
            a.median_tokens_per_second,
            b.median_tokens_per_second,
            self.ratio,
            self.median_pair_ratio,
            a.median_verify_milliseconds,
            b.median_verify_milliseconds,
            a.median_verify_gpu_milliseconds,
            b.median_verify_gpu_milliseconds,
            a.median_verify_inputs_milliseconds,
            b.median_verify_inputs_milliseconds,
            if self.pass { "pass" } else { "FAIL" }
        )
    }
}
