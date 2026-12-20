use crate::bench::bench_ab_command::BenchAbCommand;

#[test]
fn each_form_makes_its_extension_decision_only_once() {
    for (form, initial, extended) in [(BenchAbCommand::QUICK, 4, 6), (BenchAbCommand::FULL, 6, 10)] {
        assert!(form.complete(initial, false));
        assert!(!form.complete(initial, true));
        for pairs in initial + 1..extended {
            assert!(!form.complete(pairs, false));
            assert!(!form.complete(pairs, true));
        }
        assert!(form.complete(extended, false));
        assert!(form.complete(extended, true));
    }
}
