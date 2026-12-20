use std::collections::BTreeMap;
use std::sync::Arc;

use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_KEY_MISSING;
use crate::application::services::infrastructure::gguf::gguf_service::GgufService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufInfrastructure;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MockMmapService;
use crate::application::services::model::model_config::model_config_error_code::MODEL_CONFIG_INVALID;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::model::model_gguf_types::GgufModel;
use crate::domain::model::model_gguf_types::GgufTensor;
use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::model::model_types::ModelConfig;

type Metadata = BTreeMap<String, GgufValue>;

fn embedding() -> BTreeMap<String, GgufTensor> {
    let tensor = GgufTensorRecord::new("token_embd.weight".to_owned(), vec![2048, 248_320], 8, 0).place(0, 0).unwrap();
    BTreeMap::from([("token_embd.weight".to_owned(), tensor)])
}

/// The configuration of the target manifest's metadata after `edit`.
fn read(edit: impl FnOnce(&mut Metadata), tensors: BTreeMap<String, GgufTensor>) -> Result<ModelConfig, AppError> {
    let mut metadata = TargetFileManifestMock::metadata();
    edit(&mut metadata);
    let gguf = Arc::new(GgufService::new(Arc::new(MockGgufInfrastructure::new()), Arc::new(MockFilesService::new()), Arc::new(MockMmapService::new())));
    ModelConfigService::new(gguf).read(&GgufModel::new(Vec::new(), metadata, tensors))
}

fn failure(edit: impl FnOnce(&mut Metadata)) -> (ErrorCode, String) {
    let error = read(edit, embedding()).err().unwrap();
    (error.code(), error.report_inline())
}

fn set(key: &str, value: GgufValue) -> impl FnOnce(&mut Metadata) {
    let key = key.to_owned();
    move |metadata| {
        metadata.insert(key, value);
    }
}

fn invalid(text: &str) -> (ErrorCode, String) {
    (MODEL_CONFIG_INVALID, text.to_owned())
}

#[test]
fn the_target_s_metadata_gives_its_configuration() {
    let config = read(|_| (), embedding()).unwrap();
    assert_eq!((config.layers(), config.embd(), config.vocab(), config.eps(), config.streams(), config.hc_rank()), (40, 2048, 248_320, 1e-6, 4, 256));
    assert_eq!((config.recurrent().len(), &config.recurrent()[..4]), (40, &[true, true, true, false][..]));
    let gdn = config.gdn();
    assert_eq!((gdn.conv_kernel(), gdn.head(), gdn.key_heads(), gdn.value_heads()), (4, 128, 16, 32));
    let attn = config.attn();
    assert_eq!((attn.heads(), attn.kv_heads(), attn.head(), attn.rope_dims(), attn.rope_base()), (16, 2, 256, 64, 1e7));
    assert_eq!((attn.indexer_heads(), attn.indexer_head(), attn.indexer_top_k(), attn.pool()), (4, 128, 2048, 4));
    let moe = config.moe();
    assert_eq!((moe.experts(), moe.used(), moe.ffn(), moe.shared_ffn()), (256, 8, 512, 512));
    let ple = config.ple();
    assert_eq!((ple.layer(), ple.ngram(), ple.conv_kernel(), ple.head(), ple.heads()), (1, 3, 4, 128, 16));
}

#[test]
fn another_architecture_fails_with_v1_s_text() {
    assert_eq!(failure(set("general.architecture", GgufValue::Str("llama".to_owned()))), invalid("unsupported architecture llama"));
}

#[test]
fn a_missing_key_fails_with_the_gguf_service_s_text() {
    let failure = failure(|metadata| {
        metadata.remove("qwen4exp.ssm.conv_kernel");
    });
    assert_eq!(failure, (GGUF_KEY_MISSING, "missing integer metadata qwen4exp.ssm.conv_kernel".to_owned()));
}

#[test]
fn the_layer_kinds_and_the_ple_layer_fail_with_v1_s_texts() {
    let recurrent = "qwen4exp.attention.recurrent_layers";
    let missing = failure(|metadata| {
        metadata.remove(recurrent);
    });
    assert_eq!(missing, invalid("missing recurrent_layers"));
    assert_eq!(failure(set(recurrent, GgufValue::Array(vec![GgufValue::Bool(true); 3]))), invalid("one layer kind per layer"));
    assert_eq!(failure(set("qwen4exp.ple.layers", GgufValue::Array(vec![GgufValue::U64(1), GgufValue::U64(2)]))), invalid("one PLE layer"));
    assert_eq!(failure(set("qwen4exp.nextn_predict_layers", GgufValue::U64(50))), invalid("more MTP layers than blocks"));
}

#[test]
fn the_shape_checks_fail_with_v1_s_texts() {
    assert_eq!(failure(set("qwen4exp.ple.layer_multipliers", GgufValue::Array(vec![GgufValue::U64(1)]))), invalid("one PLE multiplier per n-gram position"));
    assert_eq!(failure(set("qwen4exp.ple.head_offsets", GgufValue::Array(vec![GgufValue::U64(0)]))), invalid("one PLE offset per head"));
    assert_eq!(failure(set("qwen4exp.ple.heads_per_ngram", GgufValue::U64(4))), invalid("the PLE heads fill the embedding"));
    assert_eq!(failure(set("qwen4exp.ssm.time_step_rank", GgufValue::U64(24))), invalid("value heads group key heads"));
    assert_eq!(failure(set("qwen4exp.attention.head_count_kv", GgufValue::U64(3))), invalid("query heads group key heads"));
    let empty = failure(set("qwen4exp.ple.head_vocab_sizes", GgufValue::Array(vec![GgufValue::U64(0); 16])));
    assert_eq!(empty, invalid("one PLE table size per head, none empty"));
}

#[test]
fn a_model_without_its_embedding_table_fails_with_v1_s_text() {
    let error = read(|_| (), BTreeMap::new()).err().unwrap();
    assert_eq!((error.code(), error.report_inline()), invalid("missing tensor token_embd.weight"));
}
