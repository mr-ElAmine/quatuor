use std::fs;

use serde_json::Value;

use crate::domain::kernel::kernel_abi_types::LAYOUTS;

/// A struct's name, size and field offsets.
type Layout = (String, u64, Vec<(String, u64)>);

/// The `name` of a JSON object.
fn name(value: &Value) -> String {
    value["name"].as_str().unwrap().to_owned()
}

/// The layouts the builder wrote beside `abi.h`, which the Metal compiler checks against the C structs.
fn header_layouts() -> Vec<Layout> {
    let text = fs::read_to_string(concat!(env!("OUT_DIR"), "/abi_layout.json")).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    let layout = |item: &Value| {
        let fields = item["fields"].as_array().unwrap().iter().map(|field| (name(field), field["offset"].as_u64().unwrap()));
        (name(item), item["size"].as_u64().unwrap(), fields.collect())
    };
    json["structs"].as_array().unwrap().iter().map(layout).collect()
}

#[test]
fn each_struct_has_the_size_and_offsets_of_the_c_header() {
    let rust: Vec<Layout> = LAYOUTS
        .iter()
        .map(|(name, size, fields)| ((*name).to_owned(), *size as u64, fields.iter().map(|(field, offset)| ((*field).to_owned(), *offset as u64)).collect()))
        .collect();
    assert_eq!(rust, header_layouts());
}

#[test]
fn the_header_lists_the_nine_shared_structs() {
    let names: Vec<String> = header_layouts().into_iter().map(|(name, _, _)| name).collect();
    assert_eq!(names, ["Row", "Group", "Step", "DraftStep", "DraftRow", "LabStreamParams", "LabFmaParams", "LinearParams", "ColumnParams"]);
}
