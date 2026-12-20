use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;

use dispatch2::DispatchData;
use objc2_metal::MTLComputePipelineState;
use objc2_metal::MTLCreateSystemDefaultDevice;
use objc2_metal::MTLDevice;
use objc2_metal::MTLLibrary;

use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::test::kernel_fixture::listed;
use crate::domain::kernel::test::kernel_fixture::sorted_distinct;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::KERNELS;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::LAB_KERNELS;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;

/// The lab library's list. `lab_kernel_types_unit_test.rs` checks that the lab kernel type writes exactly these names,
/// so a listed function has its lab kernel; the rule `No.Lab.Kernel` keeps that type's name out of this folder.
const LAB_LIST: &str = "kernels-lab.txt";

/// The thread limit and the static bytes per group of each production kernel on the M2 Pro, by name, keys sorted.
const LIMITS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/metal/kernel-limits.m2-pro.json");

/// The functions of an embedded Metal library, sorted.
fn functions(library: &'static [u8]) -> Vec<String> {
    let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
    let library = device.newLibraryWithData_error(&DispatchData::from_static_bytes(library)).expect("the library does not load");
    let mut names: Vec<String> = library.functionNames().to_vec().iter().map(ToString::to_string).collect();
    names.sort();
    names
}

/// Every production kernel, in index order.
fn kernels() -> impl Iterator<Item = Kernel> {
    (0..Kernel::COUNT).filter_map(Kernel::from_index)
}

#[test]
#[ignore = "real GPU: make live"]
fn every_production_function_is_a_kernel_and_every_kernel_a_function() {
    let names = sorted_distinct(kernels().map(|kernel| kernel.to_string()).collect());
    assert_eq!(functions(KERNELS), names);
}

#[test]
#[ignore = "real GPU: make live"]
fn every_lab_function_is_a_listed_lab_kernel_and_every_listed_lab_kernel_a_function() {
    assert_eq!(functions(LAB_KERNELS), listed(LAB_LIST));
}

#[test]
#[ignore = "real GPU: make live"]
fn every_lab_pipeline_builds() {
    let mut gpu = Objc2MetalInfrastructure::new().unwrap();
    for name in listed(LAB_LIST) {
        // The adapter's failures name the kernel.
        gpu.pipeline(GpuLibrary::Lab, &name).unwrap();
    }
}

#[test]
#[ignore = "real GPU: make live"]
fn every_production_pipeline_builds_and_its_thread_limit_equals_the_m2_pro_file() {
    let mut gpu = Objc2MetalInfrastructure::new().unwrap();
    let mut limits = BTreeMap::new();
    for kernel in kernels() {
        let name = kernel.to_string();
        let pipeline = gpu.pipeline(GpuLibrary::Production, &name).unwrap();
        limits.insert(name, (gpu.max_threads(&pipeline), pipeline.staticThreadgroupMemoryLength()));
    }
    let measured = serde_json::to_string_pretty(&limits).unwrap() + "\n";
    let device = gpu.device();
    let recorded = match fs::read_to_string(LIMITS) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            fs::write(LIMITS, &measured).unwrap();
            panic!("{LIMITS} was absent: it is now written with the limits of the {}; review it, then commit it", device.name());
        }
        Err(error) => panic!("cannot read {LIMITS}: {error}"),
    };
    let file: BTreeMap<String, (u32, usize)> = serde_json::from_str(&recorded).unwrap();
    let differences: Vec<String> = limits
        .iter()
        .filter(|&(name, max)| file.get(name) != Some(max))
        .map(|(name, max)| format!("{name}: {max:?} on the {}, {:?} in the file", device.name(), file.get(name)))
        .chain(file.keys().filter(|name| !limits.contains_key(*name)).map(|name| format!("{name}: in the file, not a kernel")))
        .collect();
    assert!(differences.is_empty(), "the thread limits differ from {LIMITS}:\n{}", differences.join("\n"));
    assert_eq!(recorded, measured, "{LIMITS} holds the right limits, but not in the written form (sorted keys, two-space indent)");
}
