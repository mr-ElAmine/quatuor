use std::fs;

use crate::domain::interface::infrastructure::tensor_file_infrastructure_interface::TensorFileInfrastructureInterface;
use crate::infrastructure::tensor_file::safetensors::safetensors_infrastructure::SafetensorsInfrastructure;
use crate::test::live_models_fixture::LiveModels;

/// What V1's `inspect --draft` printed: one line per tensor, its name then its shape.
const INSPECT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cli/v1/inspect/draft.txt");

#[test]
#[ignore = "real model files: make live"]
fn the_draft_tensors_are_those_of_v1_s_inspect() {
    let bytes = fs::read(LiveModels::read().draft().join("model.safetensors")).unwrap();
    let layout = SafetensorsInfrastructure.read(&bytes).unwrap();
    let lines: Vec<String> = layout.tensors().iter().map(|(name, tensor)| format!("{name:<60} {:?}", tensor.shape())).collect();
    assert_eq!(lines, fs::read_to_string(INSPECT).unwrap().lines().collect::<Vec<_>>());
    assert!(layout.tensors().values().all(|tensor| tensor.dtype() == "BF16"));
}
