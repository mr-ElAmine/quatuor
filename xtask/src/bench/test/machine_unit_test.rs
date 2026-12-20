use crate::bench::machine_types::Machine;
use crate::bench::machine_types::MachineState;

#[test]
fn the_load_is_the_first_number_that_sysctl_prints() {
    assert!((MachineState::load("{ 1.52 1.83 2.01 }\n").unwrap() - 1.52).abs() < f64::EPSILON);
}

#[test]
fn a_text_without_a_number_is_refused() {
    assert!(MachineState::load("{ }\n").is_err());
}

#[test]
fn a_calm_machine_has_a_load_below_the_limit_and_no_build() {
    let calm = |load: f64, builds: Vec<&'static str>| MachineState::new(load, builds).calm();
    assert_eq!([calm(2.49, vec![]), calm(2.5, vec![]), calm(0.5, vec!["rustc"]), calm(9.0, vec!["metal"])], [true, false, false, false]);
}

#[test]
fn a_reading_names_the_load_and_the_builds() {
    assert_eq!(MachineState::new(3.416, vec![]).to_string(), "load 3.42");
    assert_eq!(MachineState::new(1.0, vec!["rustc", "metal"]).to_string(), "load 1.00; running: rustc, metal");
}

#[test]
fn the_release_binary_and_the_test_binaries_are_gpu_processes() {
    let names = ["quatuor", "quatuor-0123abcd", "quatuor-3f2a9c41d07e5b68"];
    assert_eq!(names.map(Machine::is_gpu_process), [true; 3]);
}

#[test]
fn other_names_are_not_gpu_processes() {
    let names = ["quatuor-", "quatuor-xtask", "quatuor-0123ABCD", "quatuorx", "xquatuor", "quatuor 1", "rustc"];
    assert_eq!(names.map(Machine::is_gpu_process), [false; 7]);
}
