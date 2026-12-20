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

const TARGET: (&str, &str) = ("src/application/services/model/target/target_model_service.rs", "pub struct TargetModelService { rows: u32 }");

#[test]
fn an_impl_outside_its_type_folder_is_refused_except_from_a_block() {
    let block = ("src/application/services/model/target/blocks/target_ffn_block.rs", "use std::fmt;\nimpl TargetModelService { fn ffn(&self) {} }");
    assert_eq!(findings(&[TARGET, block]), Vec::<String>::new());
    let stray = ("src/application/services/model/draft/draft_types.rs", "impl TargetModelService { fn ffn(&self) {} }");
    let found = findings(&[TARGET, stray]);
    assert!(found[0].contains("outside its own folder"), "{found:?}");
    let types = ("src/application/services/model/target/blocks/target_ffn_types.rs", "impl TargetModelService { fn ffn(&self) {} }");
    let found = findings(&[TARGET, types]);
    assert!(found[0].contains("outside its own folder"), "{found:?}");
}

#[test]
fn a_block_file_sits_under_blocks() {
    let found = findings(&[TARGET, ("src/application/services/model/target/target_ffn_block.rs", "impl TargetModelService { fn ffn(&self) {} }")]);
    assert!(found[0].contains("belongs under `/blocks/`"), "{found:?}");
}

#[test]
fn a_block_file_holds_only_uses_and_inherent_impls() {
    for text in ["pub struct Ffn { rows: u32 }", "const ROWS: u32 = 8;", "impl Default for TargetModelService { fn default() -> Self { Self { rows: 0 } } }"] {
        let found = findings(&[TARGET, ("src/application/services/model/target/blocks/target_ffn_block.rs", text)]);
        assert!(found.iter().any(|finding| finding.contains("holds only `use` items and inherent `impl` blocks")), "{text}: {found:?}");
    }
}

#[test]
fn a_block_file_implements_only_the_type_of_the_folder_above_blocks() {
    let draft = ("src/application/services/model/draft/draft_model_service.rs", "pub struct DraftModelService { rows: u32 }");
    let block = ("src/application/services/model/target/blocks/target_ffn_block.rs", "impl DraftModelService { fn ffn(&self) {} }");
    let found = findings(&[TARGET, draft, block]);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("`impl` of `DraftModelService`, which the folder above `blocks/` does not declare"), "{found:?}");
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

#[test]
fn a_block_cannot_implement_the_views_of_its_service() {
    let views = ("src/application/services/model/target/target_views_types.rs", "pub struct Views { rows: u32 }");
    let block = ("src/application/services/model/target/blocks/target_head_block.rs", "impl Views {}");
    let found = findings(&[TARGET, views, block]);
    assert_eq!(found.len(), 1);
    assert!(found[0].contains("Views"), "{found:?}");
}

#[test]
fn service_fields_do_not_escape_the_service_folder() {
    for visibility in ["pub", "pub(crate)", "pub(in crate::application)", "pub(super)", ""] {
        let text = format!("pub struct TargetModelService {{ {visibility} rows: u32 }}");
        let found = findings(&[(TARGET.0, &text)]);
        assert_eq!(found.is_empty(), matches!(visibility, "" | "pub(super)"), "{visibility}: {found:?}");
    }
}
