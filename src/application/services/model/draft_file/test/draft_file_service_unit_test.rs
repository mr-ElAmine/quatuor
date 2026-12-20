use std::collections::BTreeMap;
use std::path::PathBuf;

use mockall::predicate::eq;
use serde_json::Value;
use serde_json::json;

use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MappedRegionMock;
use crate::application::services::infrastructure::tensor_file::test::tensor_file_mock::MockTensorFileService;
use crate::application::services::model::draft_file::draft_file_error_code::DRAFT_FILE_CONFIG_INVALID;
use crate::application::services::model::draft_file::draft_file_error_code::DRAFT_FILE_TENSOR_INVALID;
use crate::application::services::model::draft_file::draft_file_service::DraftFileService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::model::model_tensor_file_types::TensorFile;
use crate::domain::model::model_tensor_file_types::TensorFileLayout;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;
use crate::domain::model::model_types::TensorRef;
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;

fn folder() -> FilePath {
    FilePath::new(PathBuf::from("draft"))
}

/// A config.json that the draft kernels take, with the keys V1 left alone.
fn config() -> Value {
    json!({
        "num_hidden_layers": 5, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
        "intermediate_size": 6144, "rms_norm_eps": 1e-6, "rope_theta": 10_000_000, "sliding_window": 2048, "model_type": "qwen3",
        "dflash_config": {
            "block_size": 8, "target_layer_ids": [19, 23], "mask_token_id": 248_077, "selector_top_k": 16, "conv_kernel_size": 2,
            "conv_group_size": 16, "selector_rank": 64
        }
    })
}

/// The bfloat16 bytes of small whole numbers, exact in bfloat16.
fn bf16(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn matrix_values() -> Vec<f32> {
    (0..512).map(|i| ((i * 5) % 9) as f32 - 4.0).collect()
}

/// The draft file: `config` as its config.json, and a matrix, a codebook and a norm in its safetensors file.
fn open(config: &Value, quantize: bool) -> Result<DraftFileService, AppError> {
    let json = config.to_string().into_bytes();
    let mut files = MockFilesService::new();
    files.expect_read().with(eq(folder().join("config.json"))).times(1).return_once(move |_| Ok(json));
    let mut bytes = bf16(matrix_values().into_iter());
    bytes.extend(bf16((0..8).map(|v| v as f32)));
    bytes.extend(bf16([1.0, 2.0].into_iter()));
    let tensors = BTreeMap::from([
        ("layers.0.mlp.up_proj.weight".to_owned(), TensorFileTensor::new("BF16".to_owned(), vec![2, 256], 0..1024)),
        ("candidate_selector.predecessor_codebook".to_owned(), TensorFileTensor::new("BF16".to_owned(), vec![4, 2], 1024..1040)),
        ("norm.weight".to_owned(), TensorFileTensor::new("BF16".to_owned(), vec![2], 1040..1044)),
    ]);
    let file = TensorFile::new(Box::new(MappedRegionMock::new(bytes)), TensorFileLayout::new(tensors));
    let mut tensor_files = MockTensorFileService::new();
    tensor_files.expect_open().with(eq(folder().join("model.safetensors"))).times(1).return_once(move |_| Ok(file));
    DraftFileService::open(&files, &tensor_files, &folder(), quantize)
}

/// The error of a config.json that `edit` changes, read before the safetensors file.
fn failure(edit: impl FnOnce(&mut Value)) -> (ErrorCode, String) {
    let mut config = config();
    edit(&mut config);
    let mut files = MockFilesService::new();
    let json = serde_json::to_vec(&config).unwrap();
    files.expect_read().times(1).return_once(move |_| Ok(json));
    let error = DraftFileService::open(&files, &MockTensorFileService::new(), &folder(), true).err().unwrap();
    (error.code(), error.report_inline())
}

fn invalid(text: &str) -> (ErrorCode, String) {
    (DRAFT_FILE_CONFIG_INVALID, text.to_owned())
}

#[test]
fn open_reads_the_config_then_the_tensors_in_name_order() {
    let draft = open(&config(), true).unwrap();
    let config = draft.config();
    assert_eq!((config.layers(), config.embd(), config.heads(), config.kv_heads(), config.head(), config.ffn()), (5, 2048, 16, 2, 128, 6144));
    assert_eq!(
        (config.eps(), config.rope_base(), config.targets(), config.mask(), config.window(), config.rank()),
        (1e-6, 1e7, &[19, 23][..], 248_077, 2048, 64)
    );
    let tensors: Vec<(&str, GgmlType, &[usize], bool)> =
        draft.tensors().iter().map(|tensor| (tensor.name(), tensor.format(), tensor.dims(), tensor.is_matrix())).collect();
    let expected: [(&str, GgmlType, &[usize], bool); 3] = [
        ("candidate_selector.predecessor_codebook", GgmlType::Bf16, &[2, 4], false),
        ("layers.0.mlp.up_proj.weight", GgmlType::Q8_0, &[256, 2], true),
        ("norm.weight", GgmlType::Bf16, &[2], false),
    ];
    assert_eq!(tensors, expected);
    assert_eq!(draft.bytes(&draft.tensors()[2]), bf16([1.0, 2.0].into_iter()));
}

#[test]
fn without_quantize_every_tensor_stays_bfloat16() {
    let draft = open(&config(), false).unwrap();
    assert!(draft.tensors().iter().all(|tensor: &TensorRef| tensor.format() == GgmlType::Bf16));
}

#[test]
fn repack_lays_out_the_matrix_in_its_format() {
    for (quantize, format) in [(true, GgmlType::Q8_0), (false, GgmlType::Bf16)] {
        let draft = open(&config(), quantize).unwrap();
        let matrix = draft.tensors()[1].clone();
        let layout = ColumnMatrix::of(format).unwrap();
        let (words, scales) = layout.planes(2, 256);
        let (mut codes, mut meta) = (vec![0u32; words], vec![0u16; scales]);
        draft.repack(&matrix, &mut codes, &mut meta).unwrap();
        let stored = if quantize { GgmlType::quantize_q8_0(&matrix_values()) } else { bf16(matrix_values().into_iter()) };
        let (mut expected, mut expected_meta) = (vec![0u32; words], vec![0u16; scales]);
        let row = stored.len() / 2;
        layout.repack(256, 2, |r| &stored[r * row..][..row], &mut expected, &mut expected_meta);
        assert_eq!((codes, meta), (expected, expected_meta));
    }
}

#[test]
fn repack_refuses_a_vector_and_planes_of_the_wrong_size() {
    let draft = open(&config(), true).unwrap();
    let (matrix, norm) = (draft.tensors()[1].clone(), draft.tensors()[2].clone());
    let mut codes = vec![0u32; 32 * 68];
    assert_eq!(draft.repack(&norm, &mut codes, &mut []).err().unwrap().code(), DRAFT_FILE_TENSOR_INVALID);
    assert_eq!(draft.repack(&matrix, &mut codes[1..], &mut []).err().unwrap().code(), DRAFT_FILE_TENSOR_INVALID);
}

#[test]
fn a_missing_key_fails_with_v1_s_text() {
    let missing = |key: &'static str| move |config: &mut Value| drop(config.as_object_mut().unwrap().remove(key));
    assert_eq!(failure(missing("hidden_size")), invalid("no hidden_size in the draft config"));
    assert_eq!(failure(missing("rms_norm_eps")), invalid("no rms_norm_eps"));
    assert_eq!(failure(missing("rope_theta")), invalid("no rope_theta"));
    assert_eq!(failure(missing("dflash_config")), invalid("no target_layer_ids"));
}

#[test]
fn a_config_the_kernels_do_not_take_fails_with_v1_s_text() {
    let dflash = |key: &'static str, value: u64| move |config: &mut Value| config["dflash_config"][key] = json!(value);
    assert_eq!(failure(dflash("block_size", 16)), invalid("the draft's block is not 8 rows"));
    assert_eq!(failure(dflash("selector_top_k", 8)), invalid("the selector does not keep 16 candidates"));
    assert_eq!(failure(dflash("conv_group_size", 8)), invalid("the kernels take two-tap convolutions in groups of 16"));
    let heads = failure(|config: &mut Value| config["num_attention_heads"] = json!(8));
    assert_eq!(heads, invalid("kernels/draft.metal takes 2048 wide rows, 16 query heads and 2 key-value heads of 128"));
}

#[test]
fn a_config_that_is_not_json_fails_with_its_path() {
    let mut files = MockFilesService::new();
    files.expect_read().times(1).return_once(|_| Ok(b"{".to_vec()));
    let error = DraftFileService::open(&files, &MockTensorFileService::new(), &folder(), true).err().unwrap();
    assert_eq!(error.code(), DRAFT_FILE_CONFIG_INVALID);
    assert!(error.report_inline().starts_with("invalid draft config draft/config.json: EOF while parsing"));
}
