use crate::bench::probe_types::{Probe, ProbeComparison};

fn sample(start: f64, read: f64, encode: f64) -> Probe {
    let report = format!(
        "loading\rprompt: 4502 tokens in {read} s (8.4 s on the GPU, inputs 0.1 s, encoding 0.3 s)\n\
         128 tokens: 10.1 tok/s, 24.7 ms per cycle: inputs 0.1, encoding {encode}, wait 10.0 of which GPU 9.0"
    );
    Probe::read(start, &report).unwrap()
}

#[test]
fn the_record_distinguishes_prompt_timings_from_per_cycle_encoding() {
    let sample = serde_json::to_value(sample(7.5, 9.2, 0.55)).unwrap();
    assert_eq!(sample["prompt_gpu_seconds"], 8.4);
    assert_eq!(sample["prompt_input_seconds"], 0.1);
    assert_eq!(sample["prompt_encode_seconds"], 0.3);
    assert_eq!(sample["encode_milliseconds"], 0.55);
}

#[test]
fn the_cycle_counter_and_the_long_prompt_have_separate_limits() {
    let a = sample(10.0, 10.0, 1.0);
    let comparisons = Probe::compare(&[vec![a; 3], vec![sample(10.31, 10.09, 1.02), sample(10.31, 10.09, 1.02), sample(1.0, 50.0, 40.0)]]);
    assert_eq!(comparisons.iter().map(ProbeComparison::passes).collect::<Vec<_>>(), [false, true, true]);
    assert!(comparisons[2].close());
    let failures = Probe::compare(&[vec![a], vec![sample(10.0, 10.2, 1.03)]]);
    assert_eq!(failures.iter().map(ProbeComparison::passes).collect::<Vec<_>>(), [true, false, false]);
}

#[test]
fn a_short_prompt_or_a_missing_cycle_counter_cannot_pass() {
    for report in [
        "prompt: 4495 tokens in 9.0 s\nms per cycle: inputs 1, encoding 1, wait 2",
        "prompt: 4502 tokens in 9.0 s\n",
        "prompt: 4502 tokens in 9.0 s (8 s on the GPU, inputs 0.1 s, encoding 0.3 s)\nms per cycle: inputs 1, encoding NaN, wait 2",
        "prompt: 4502 tokens in 9.0 s (NaN s on the GPU, inputs 0.1 s, encoding 0.3 s)\nms per cycle: inputs 1, encoding 1, wait 2",
    ] {
        assert!(Probe::read(1.0, report).is_err());
    }
}
