use std::path::PathBuf;

use crate::check::rust_source_types::RustSource;
use crate::check::structure_check::StructureCheck;

fn findings(files: &[(&str, &str)]) -> Vec<String> {
    let sources: Vec<RustSource> = files.iter().map(|(path, text)| RustSource::parse(PathBuf::from(path), text).expect("the fixture parses")).collect();
    let borrowed: Vec<&RustSource> = sources.iter().collect();
    StructureCheck::findings(&borrowed)
}

#[test]
fn a_service_in_its_layer_named_after_its_file_passes() {
    assert_eq!(findings(&[("src/application/services/clock/clock_service.rs", "pub struct ClockService { tick: u64 }")]), Vec::<String>::new());
}

#[test]
fn a_file_name_without_a_role_is_refused() {
    let found = findings(&[("src/domain/clock/clock.rs", "pub struct Clock { tick: u64 }")]);
    assert!(found[0].contains("no role"), "{found:?}");
}

#[test]
fn a_role_outside_its_layer_is_refused() {
    let found = findings(&[("src/domain/clock/clock_service.rs", "pub struct ClockService { tick: u64 }")]);
    assert!(found[0].contains("belongs under `/src/application/services/`"), "{found:?}");
}

#[test]
fn a_service_whose_main_type_has_another_name_is_refused() {
    let found = findings(&[("src/application/services/clock/clock_service.rs", "pub struct Timer { tick: u64 }")]);
    assert!(found[0].contains("`ClockService`"), "{found:?}");
}

#[test]
fn an_interface_file_holds_traits_only() {
    let found = findings(&[("src/domain/interface/clock_interface.rs", "pub trait Clock {}\npub const TICK: u64 = 1;")]);
    assert!(found[0].contains("traits only"), "{found:?}");
}

#[test]
fn an_impl_outside_its_type_folder_is_refused_except_from_blocks() {
    let owner = ("src/application/services/model/target/target_model_service.rs", "pub struct TargetModelService { rows: u32 }");
    let block = ("src/application/services/model/target/blocks/target_ffn_types.rs", "impl TargetModelService { fn ffn(&self) {} }");
    assert_eq!(findings(&[owner, block]), Vec::<String>::new());
    let stray = ("src/application/services/model/draft/draft_types.rs", "impl TargetModelService { fn ffn(&self) {} }");
    let found = findings(&[owner, stray]);
    assert!(found[0].contains("outside its own folder"), "{found:?}");
}

#[test]
fn a_unit_struct_needs_a_trait_impl() {
    let found = findings(&[("src/domain/clock/clock_types.rs", "pub struct Clock;")]);
    assert!(found[0].contains("implements no trait"), "{found:?}");
    assert_eq!(
        findings(&[("src/domain/clock/clock_types.rs", "pub struct Clock;\nimpl Default for Clock { fn default() -> Self { Clock } }")]),
        Vec::<String>::new()
    );
}

#[test]
fn an_error_code_file_is_listed_by_its_layer_aggregator() {
    let owner = ("src/application/services/gpu/gpu_error_code.rs", "pub const ALL: [u8; 0] = [];");
    let silent = ("src/application/application_error_code.rs", "pub const ALL: [u8; 0] = [];");
    let found = findings(&[owner, silent]);
    assert!(found[0].contains("missing from src/application/application_error_code.rs"), "{found:?}");
    let listing = ("src/application/application_error_code.rs", "pub const ALL: [&[u8]; 1] = [gpu_error_code::ALL];");
    assert_eq!(findings(&[owner, listing]), Vec::<String>::new());
}

#[test]
fn a_test_folder_is_declared_under_cfg_test() {
    let test = ("src/domain/clock/test/clock_unit_test.rs", "");
    let found = findings(&[("src/domain/clock/mod.rs", "mod test;"), test]);
    assert!(found[0].contains("src/domain/clock/test: not declared"), "{found:?}");
    assert_eq!(findings(&[("src/domain/clock/mod.rs", "#[cfg(test)]\nmod test;"), test]), Vec::<String>::new());
}
