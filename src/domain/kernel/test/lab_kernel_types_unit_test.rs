use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::domain::kernel::test::kernel_fixture::listed;
use crate::domain::kernel::test::kernel_fixture::sorted_distinct;

#[test]
fn index_is_a_dense_bijection_onto_0_to_100() {
    assert_eq!(LabKernel::COUNT, 100);
    for index in 0..LabKernel::COUNT {
        assert_eq!(LabKernel::from_index(index).map(LabKernel::index), Some(index));
    }
    assert!(LabKernel::from_index(LabKernel::COUNT).is_none());
}

#[test]
fn the_names_are_distinct_and_equal_the_lab_library_list() {
    let names = (0..LabKernel::COUNT).filter_map(LabKernel::from_index).map(|kernel| kernel.to_string()).collect();
    assert_eq!(sorted_distinct(names), listed("kernels-lab.txt"));
}
