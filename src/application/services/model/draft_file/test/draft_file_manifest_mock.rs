use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use serde_json::json;

use crate::application::services::model::draft_file::validation::draft_config_schema::DraftConfigSchema;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::model::model_types::DraftConfig;
use crate::domain::model::model_types::TensorRef;

/// The draft as `tests/model/draft.manifest.json` describes it, without a weight: its configuration and its
/// tensors in name order. Repacking leaves its output alone; every tensor reads as zeros.
pub struct DraftFileManifestMock {
    config: DraftConfig,
    tensors: Vec<TensorRef>,
    /// Zeros, as many bytes as the largest tensor holds.
    zeros: Vec<u8>,
}

impl DraftFileManifestMock {
    /// The committed manifest, from the root of the repository; `cargo xtask manifests` writes it again.
    pub const PATH: &str = "tests/model/draft.manifest.json";

    /// The draft of the committed manifest, `Q8_0` where V1 quantizes with `quantize`.
    pub fn read(quantize: bool) -> Self {
        let bytes = fs::read(Self::PATH).expect("tests/model/draft.manifest.json is missing: run `cargo xtask manifests`");
        let document: Value = serde_json::from_slice(&bytes).expect("the draft manifest is JSON");
        let config_json = serde_json::to_vec(&document["config"]).expect("JSON values print");
        let path = FilePath::new(PathBuf::from(Self::PATH));
        let config = DraftConfigSchema::from_json(&config_json, &path).and_then(DraftConfigSchema::into_config).expect("the manifest's configuration");
        let mut offset = 0;
        let mut tensors = Vec::new();
        for tensor in document["tensors"].as_array().expect("a list of tensors") {
            let dims: Vec<usize> =
                tensor["dims"].as_array().expect("dims").iter().map(|dim| usize::try_from(dim.as_u64().expect("a dim")).expect("a dim in range")).collect();
            // The draft's file holds bfloat16 values: two bytes each.
            let size = dims.iter().product::<usize>() * 2;
            tensors.push(TensorRef::draft(tensor["name"].as_str().expect("a name").to_owned(), dims, quantize, offset..offset + size));
            offset += size;
        }
        let largest = tensors.iter().map(|tensor: &TensorRef| tensor.range().len()).max().unwrap_or(0);
        Self { config, tensors, zeros: vec![0; largest] }
    }

    /// The manifest of a draft: the keys of its config.json that the engine reads, and the name and dims (row
    /// length first) of every tensor; no weight, no path.
    pub fn manifest(config_json: &[u8], tensors: &[TensorRef]) -> String {
        let schema = DraftConfigSchema::from_json(config_json, &FilePath::new(PathBuf::from("config.json"))).expect("the draft's config.json");
        let config = serde_json::to_string_pretty(&schema).expect("the schema prints");
        let lines: Vec<String> = tensors.iter().map(|tensor| format!("    {}", json!({ "name": tensor.name(), "dims": tensor.dims() }))).collect();
        format!("{{\n  \"config\": {},\n  \"tensors\": [\n{}\n  ]\n}}\n", config.replace('\n', "\n  "), lines.join(",\n"))
    }
}

impl DraftFileServiceInterface for DraftFileManifestMock {
    fn config(&self) -> &DraftConfig {
        &self.config
    }

    fn tensors(&self) -> &[TensorRef] {
        &self.tensors
    }

    fn repack(&self, _tensor: &TensorRef, _codes: &mut [u32], _scales: &mut [u16]) -> Result<(), AppError> {
        Ok(())
    }

    fn bytes(&self, tensor: &TensorRef) -> &[u8] {
        &self.zeros[..tensor.range().len()]
    }
}
