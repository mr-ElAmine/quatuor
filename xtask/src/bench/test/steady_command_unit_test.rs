use crate::bench::steady_command::SteadyCommand;
use crate::bench::test::bench_point_unit_test::line;

const PROBE: &str = r#"{"result":{"probes":200,"p99":3.0,"max":21.0,"over_frame_percent":0.5}}"#;

#[test]
fn the_warmup_and_incomplete_probe_are_excluded() {
    let journal = [line(16, 100.0), line(16, 245.0), line(16, 251.0)].join("\n");
    let summary = SteadyCommand::summarize(&journal, 2, &format!("{PROBE}\n{PROBE}\npartial"), 2).unwrap();
    assert_eq!(summary["median"], 248.0);
    assert_eq!(summary["at_least_250"], 1);
    assert_eq!(summary["generated_per_run"], 2800);
    assert_eq!(summary["probes"], 400);
    assert_eq!(summary["over_frame"], 2);
    assert!(SteadyCommand::summarize(&journal, 1, PROBE, 1).is_err());
    assert!(SteadyCommand::summarize(&journal, 2, PROBE, 0).is_err());
    assert!(SteadyCommand::summarize(&journal, 2, PROBE, 2).is_err());
}

#[test]
fn different_amounts_of_work_are_rejected() {
    let warmup = line(16, 100.0);
    for changed in [line(8, 200.0), warmup.replace("0.7", "0.6"), warmup.replace("256", "64")] {
        assert!(SteadyCommand::summarize(&format!("{warmup}\n{changed}"), 1, PROBE, 1).is_err());
    }
}

#[test]
fn swap_counts_use_the_machines_page_size() {
    assert_eq!(SteadyCommand::swap_bytes("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts:   10.\n"), Some(163_840));
    assert_eq!(SteadyCommand::swap_bytes("Swapouts: 10."), None);
}
