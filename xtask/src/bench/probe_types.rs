use serde::Serialize;

use crate::bench::bench_point_types::{BenchComparison, BenchSide};
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;

/// Timings from two unmodified CLI invocations, including V1's own cycle counters.
#[derive(Clone, Copy, Serialize)]
pub struct Probe {
    startup_seconds: f64,
    prompt_tokens_per_second: f64,
    prompt_gpu_seconds: f64,
    prompt_input_seconds: f64,
    prompt_encode_seconds: f64,
    encode_milliseconds: f64,
}

#[derive(Serialize)]
pub struct ProbeComparison {
    name: &'static str,
    a: Vec<f64>,
    b: Vec<f64>,
    ratio: f64,
    limit: f64,
    pass: bool,
}

impl Probe {
    pub const TOKENS: usize = 4502;
    pub fn read(startup_seconds: f64, stderr: &str) -> Result<Self, CheckError> {
        let duration = |name: &str, value: Option<&str>| {
            let number = value.and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0);
            number.or_fail(|| format!("invalid {name} in the run report: {value:?}"))
        };
        let prompt = format!("prompt: {} tokens in ", Self::TOKENS);
        let line = stderr.split_once(&prompt).and_then(|(_, s)| s.lines().next()).or_fail(|| format!("missing {prompt}"))?;
        let seconds = duration("prompt duration", line.split_once(" s").map(|(s, _)| s))?;
        let prompt_part = |start: &str, end: &str| {
            let value = line.split_once(start).and_then(|(_, tail)| tail.split_once(end)).and_then(|(s, _)| s.parse::<f64>().ok());
            value.filter(|v| v.is_finite() && *v >= 0.0).or_fail(|| format!("missing prompt timing after {start:?} in {line:?}"))
        };
        let encode = duration(
            "cycle encoding time",
            stderr
                .split_once("ms per cycle: inputs ")
                .and_then(|(_, s)| s.split_once(", encoding "))
                .and_then(|(_, s)| s.split_once(", wait "))
                .map(|(s, _)| s),
        )?;
        Ok(Self {
            startup_seconds,
            prompt_tokens_per_second: Self::TOKENS as f64 / seconds,
            prompt_gpu_seconds: prompt_part(" s (", " s on the GPU")?,
            prompt_input_seconds: prompt_part(", inputs ", " s")?,
            prompt_encode_seconds: prompt_part(", encoding ", " s)")?,
            encode_milliseconds: encode,
        })
    }

    pub fn compare(samples: &[Vec<Self>; 2]) -> Vec<ProbeComparison> {
        if samples[0].is_empty() {
            return Vec::new();
        }
        let compare = |name, limit, larger: bool, get: fn(&Self) -> f64| {
            let [a, b] = samples.each_ref().map(|side| side.iter().map(get).collect::<Vec<_>>());
            let ratio = BenchSide::median(&b) / BenchSide::median(&a);
            ProbeComparison { name, a, b, ratio, limit, pass: if larger { ratio >= limit } else { ratio <= limit } }
        };
        vec![
            compare("startup_seconds", 1.03, false, |s| s.startup_seconds),
            compare("prompt_tokens_per_second", BenchComparison::LIMIT, true, |s| s.prompt_tokens_per_second),
            compare("encode_milliseconds", 1.02, false, |s| s.encode_milliseconds),
        ]
    }
}

impl ProbeComparison {
    pub fn close(&self) -> bool {
        BenchComparison::near_limit(self.ratio, self.limit)
    }
    pub fn passes(&self) -> bool {
        self.pass
    }
    pub fn row(&self) -> String {
        format!(
            "{}: A {:.4}, B {:.4}, B/A {:.4}, limit {:.2} ({})",
            self.name,
            BenchSide::median(&self.a),
            BenchSide::median(&self.b),
            self.ratio,
            self.limit,
            if self.pass { "pass" } else { "fail" }
        )
    }
}
