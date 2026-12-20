use std::collections::BTreeSet;

use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::test::kernel_fixture::listed;
use crate::domain::kernel::test::kernel_fixture::sorted_distinct;
use crate::test::recordings_fixture::recording;
use crate::test::replay_fixture::ReplayScenario;

#[test]
fn index_is_a_dense_bijection_onto_0_to_248() {
    assert_eq!(Kernel::COUNT, 248);
    for index in 0..Kernel::COUNT {
        assert_eq!(Kernel::from_index(index).map(Kernel::index), Some(index));
    }
    assert!(Kernel::from_index(Kernel::COUNT).is_none());
}

#[test]
fn the_names_are_distinct_and_equal_the_production_library_list() {
    let names = (0..Kernel::COUNT).filter_map(Kernel::from_index).map(|kernel| kernel.to_string()).collect();
    assert_eq!(sorted_distinct(names), listed("kernels-production.txt"));
}

#[test]
fn the_kernels_that_no_replayed_scenario_dispatches_are_the_committed_coverage_list() {
    // Each replay test requires its dispatches to count the kernels of its scenario (`ReplayScenario::check`), so this
    // union is that of the kernels the replay of a-g dispatches.
    let dispatched: BTreeSet<String> = ReplayScenario::every().iter().flat_map(|scenario| scenario.kernels().into_keys()).collect();
    let names = (0..Kernel::COUNT).filter_map(Kernel::from_index).map(|kernel| kernel.to_string()).filter(|name| !dispatched.contains(name)).collect();
    let listed: Vec<String> = recording("coverage.txt").lines().map(str::to_owned).collect();
    assert_eq!(sorted_distinct(names), listed, "the kernels without coverage changed: write the new list into tests/recordings/v1/coverage.txt");
}
