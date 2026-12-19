use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::test::kernel_fixture::listed;
use crate::domain::kernel::test::kernel_fixture::sorted_distinct;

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
