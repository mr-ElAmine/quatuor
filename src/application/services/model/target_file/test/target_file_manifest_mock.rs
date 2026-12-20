use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use serde_json::Map;
use serde_json::Value;
use serde_json::json;

use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::gguf_service::GgufService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufInfrastructure;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MockMmapService;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_gguf_types::GgufModel;
use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::model::model_types::ModelConfig;
use crate::domain::model::model_types::RowSelection;
use crate::domain::model::model_types::TensorRef;
use crate::domain::model::model_vocabulary_types::TokenizerVocabulary;
use crate::domain::quant::quant_types::GgmlType;

/// The token types of the vocabulary that the manifest lists by id; every other token is normal (1).
const SPECIAL_TYPES: [(&str, u64); 2] = [("control", 3), ("user_defined", 4)];

/// The target as `tests/model/target.manifest.json` describes it, without a weight: its configuration, the tensors
/// the engine loads, and a vocabulary of token types only. Repacking and dequantizing leave their output alone;
/// embedding and PLE rows read as zeros.
pub struct TargetFileManifestMock {
    config: ModelConfig,
    tensors: Vec<TensorRef>,
    vocabulary: TokenizerVocabulary,
}

impl TargetFileManifestMock {
    /// The committed manifest, from the root of the repository; `cargo xtask manifests` writes it again.
    pub const PATH: &str = "tests/model/target.manifest.json";

    /// The target of the committed manifest.
    pub fn read() -> Self {
        Self::retyped(|_, type_id| type_id)
    }

    /// The target of the committed manifest in other formats: `retype` gives the GGML type of each tensor from its name
    /// and its type in the manifest.
    pub fn retyped(retype: impl Fn(&str, u32) -> u32) -> Self {
        let document = Self::document();
        let gguf = Self::gguf();
        let entries: Vec<(String, u32, Vec<u64>)> = document["tensors"]
            .as_array()
            .expect("a list of tensors")
            .iter()
            .map(|tensor| {
                let (name, type_id, dims) = Self::entry(tensor);
                let type_id = retype(&name, type_id);
                (name, type_id, dims)
            })
            .collect();
        let place = |(name, type_id, dims): &(String, u32, Vec<u64>)| {
            (name.clone(), GgufTensorRecord::new(name.clone(), dims.clone(), *type_id, 0).place(0, 0).expect("an offset in range"))
        };
        let model = GgufModel::new(Vec::new(), Self::metadata(), entries.iter().map(place).collect());
        let config = ModelConfigService::new(Arc::clone(&gguf)).read(&model).expect("the manifest's configuration");
        let mut offset = 0;
        let mut loaded = Vec::new();
        for (name, type_id, dims) in entries {
            let format = GgmlType::from_id(type_id).expect("a known GGML type");
            let dims: Vec<usize> = dims.iter().map(|&dim| dim as usize).collect();
            let size = format.row_bytes(dims[0]).expect("whole blocks") * dims[1..].iter().product::<usize>();
            if TensorName::new(&name).is_wanted(config.layers()) {
                loaded.push(TensorRef::target(name, format, dims, 0, offset..offset + size));
            }
            offset += size;
        }
        let mut types = vec![1; config.vocab()];
        for (kind, ty) in SPECIAL_TYPES {
            for id in document[kind].as_array().expect("a list of token ids") {
                types[usize::try_from(id.as_u64().expect("a token id")).expect("an id in range")] = ty;
            }
        }
        let text = |key: &str| gguf.meta_str(&model, key).expect("a tokenizer key");
        let eos = u32::try_from(gguf.meta_u64(&model, "tokenizer.ggml.eos_token_id").expect("the end-of-sequence id")).expect("an id in range");
        let vocabulary = TokenizerVocabulary::new(text("tokenizer.ggml.model"), text("tokenizer.ggml.pre"), Vec::new(), types, Vec::new(), eos);
        Self { config, tensors: loaded, vocabulary }
    }

    /// The name of every tensor of the manifest, in its order: the tensors the engine loads and the others.
    pub fn names() -> Vec<String> {
        Self::document()["tensors"].as_array().expect("a list of tensors").iter().map(|tensor| Self::entry(tensor).0).collect()
    }

    /// The metadata of the committed manifest, as the GGUF reader gives it.
    pub fn metadata() -> BTreeMap<String, GgufValue> {
        let document = Self::document();
        let entries = document["metadata"].as_object().expect("a metadata object");
        entries.iter().map(|(key, value)| (key.clone(), Self::decode(value))).collect()
    }

    /// The manifest of a model: the metadata that the configuration and the tokenizer read (`general.architecture`,
    /// every `qwen4exp.` key, the tokenizer's model, pre-tokenizer and end-of-sequence id), the control and
    /// user-defined token ids of `types`, and the name, GGML type and dims of every tensor; no weight, no path.
    pub fn manifest(model: &GgufModel, types: &[u64]) -> String {
        let kept = |key: &str| {
            key.starts_with("qwen4exp.") || ["general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.eos_token_id"].contains(&key)
        };
        let metadata: Map<String, Value> =
            model.key_values().iter().filter(|(key, _)| kept(key)).map(|(key, value)| (key.clone(), Self::encode(value))).collect();
        let mut head = Map::new();
        head.insert("metadata".to_owned(), Value::Object(metadata));
        for (kind, ty) in SPECIAL_TYPES {
            let ids: Vec<usize> = types.iter().enumerate().filter(|&(_, &token)| token == ty).map(|(id, _)| id).collect();
            head.insert(kind.to_owned(), json!(ids));
        }
        let head = serde_json::to_string_pretty(&Value::Object(head)).expect("JSON values print");
        // The tensors follow the head's keys, one per line.
        let tensors: Vec<String> = model
            .tensors()
            .values()
            .map(|tensor| format!("    {}", json!({ "name": tensor.name(), "type": tensor.type_id(), "dims": tensor.dims() })))
            .collect();
        format!("{},\n  \"tensors\": [\n{}\n  ]\n}}\n", head.trim_end_matches('}').trim_end(), tensors.join(",\n"))
    }

    fn document() -> Value {
        let bytes = fs::read(Self::PATH).expect("tests/model/target.manifest.json is missing: run `cargo xtask manifests`");
        serde_json::from_slice(&bytes).expect("the target manifest is JSON")
    }

    /// A GGUF service for the metadata reads alone: it never opens a file.
    fn gguf() -> Arc<dyn GgufServiceInterface> {
        Arc::new(GgufService::new(Arc::new(MockGgufInfrastructure::new()), Arc::new(MockFilesService::new()), Arc::new(MockMmapService::new())))
    }

    /// The name, the GGML type and the dims of a tensor of the manifest.
    fn entry(tensor: &Value) -> (String, u32, Vec<u64>) {
        let dims = tensor["dims"].as_array().expect("dims").iter().map(|dim| dim.as_u64().expect("a dim")).collect();
        let type_id = u32::try_from(tensor["type"].as_u64().expect("a type")).expect("a type in range");
        (tensor["name"].as_str().expect("a name").to_owned(), type_id, dims)
    }

    fn encode(value: &GgufValue) -> Value {
        match value {
            GgufValue::U64(number) => json!({ "u64": number }),
            GgufValue::I64(number) => json!({ "i64": number }),
            GgufValue::F64(number) => json!({ "f64": number }),
            GgufValue::Bool(flag) => json!({ "bool": flag }),
            GgufValue::Str(text) => json!({ "str": text }),
            GgufValue::Array(items) => json!({ "array": items.iter().map(Self::encode).collect::<Vec<_>>() }),
        }
    }

    fn decode(value: &Value) -> GgufValue {
        let (kind, inner) = value.as_object().and_then(|object| object.iter().next()).expect("a tagged metadata value");
        match kind.as_str() {
            "u64" => GgufValue::U64(inner.as_u64().expect("a u64")),
            "i64" => GgufValue::I64(inner.as_i64().expect("an i64")),
            "f64" => GgufValue::F64(inner.as_f64().expect("an f64")),
            "bool" => GgufValue::Bool(inner.as_bool().expect("a bool")),
            "str" => GgufValue::Str(inner.as_str().expect("a string").to_owned()),
            "array" => GgufValue::Array(inner.as_array().expect("an array").iter().map(Self::decode).collect()),
            other => panic!("unknown metadata kind {other}"),
        }
    }
}

impl TargetFileServiceInterface for TargetFileManifestMock {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn tensors(&self) -> &[TensorRef] {
        &self.tensors
    }

    fn repack(&self, _tensor: &TensorRef, _selection: RowSelection<'_>, _codes: &mut [u32], _scales: &mut [u16]) -> Result<(), AppError> {
        Ok(())
    }

    fn dequantize(&self, _tensor: &TensorRef, _out: &mut [f32]) -> Result<(), AppError> {
        Ok(())
    }

    fn embedding_row(&self, _token: u32, out: &mut [f32]) -> Result<(), AppError> {
        out.fill(0.0);
        Ok(())
    }

    fn ple_rows(&self, _rows: &[usize], out: &mut [f32]) -> Result<(), AppError> {
        out.fill(0.0);
        Ok(())
    }

    fn prefetch(&self, _token: u32, _rows: &[usize]) -> Result<(), AppError> {
        Ok(())
    }

    fn vocabulary(&self) -> &TokenizerVocabulary {
        &self.vocabulary
    }
}
