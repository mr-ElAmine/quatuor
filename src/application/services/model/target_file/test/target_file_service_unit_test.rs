use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::gguf_service::GgufService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufInfrastructure;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MappedRegionAdvice;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MappedRegionMock;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MockMmapService;
use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::target_file_error_code::TARGET_FILE_TENSOR_INVALID;
use crate::application::services::model::target_file::target_file_error_code::TARGET_FILE_TENSOR_MISSING;
use crate::application::services::model::target_file::target_file_error_code::TARGET_FILE_VOCABULARY_INVALID;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::files::files_types::FilePath;
use crate::domain::files::files_types::MapAdvice;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::mmap_service_interface::MappedRegionServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_gguf_types::GgufLayout;
use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::model::model_types::RowSelection;
use crate::domain::model::model_types::TensorRef;
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;
use crate::test::error_code_fixture::TEST_FAILED;

const F32: u32 = 0;
const Q8_0: u32 = 8;

fn folder() -> FilePath {
    FilePath::new(PathBuf::from("model"))
}

fn shard() -> FilePath {
    FilePath::new(PathBuf::from("model").join("m.gguf"))
}

fn floats(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

/// The values of the `Q8_0` matrices: `output.weight` (2 rows of 256) and the 2 experts of 1 row of `blk.0.ffn_up_exps.weight`.
fn matrix_values(seed: usize) -> Vec<f32> {
    (0..512).map(|i| ((i * seed) % 7) as f32 - 3.0).collect()
}

/// A model of 6 tensors: the two embedding tables, two norms (one of the MTP layer 40), a matrix and an expert
/// stack; `extra` replaces or adds tensors.
fn tensors(extra: &[(&str, u32, &[u64], Vec<u8>)]) -> (Vec<GgufTensorRecord>, Vec<u8>) {
    let mut all: Vec<(&str, u32, &[u64], Vec<u8>)> = vec![
        ("token_embd.weight", F32, &[4, 3], floats((0..12).map(|v| v as f32 + 100.0))),
        ("per_layer_token_embd.weight", F32, &[2, 5], floats((0..10).map(|v| v as f32))),
        ("blk.0.attn_norm.weight", F32, &[4], floats([1.0, 2.0, 3.0, 4.0].into_iter())),
        ("blk.40.nextn.norm.weight", F32, &[4], floats([0.0; 4].into_iter())),
        ("output.weight", Q8_0, &[256, 2], GgmlType::quantize_q8_0(&matrix_values(1))),
        ("blk.0.ffn_up_exps.weight", Q8_0, &[256, 1, 2], GgmlType::quantize_q8_0(&matrix_values(3))),
    ];
    for tensor in extra {
        all.retain(|(name, ..)| *name != tensor.0);
        all.push(tensor.clone());
    }
    let (mut records, mut bytes) = (Vec::new(), Vec::new());
    for (name, type_id, dims, data) in all {
        records.push(GgufTensorRecord::new(name.to_owned(), dims.to_vec(), type_id, bytes.len() as u64));
        bytes.extend(data);
    }
    (records, bytes)
}

fn strings(items: &[&str]) -> GgufValue {
    GgufValue::Array(items.iter().map(|item| GgufValue::Str((*item).to_owned())).collect())
}

/// The target file of the manifest's metadata, a 3-token vocabulary and the tensor `records`, its one shard mapped as `region`.
fn open_over(
    records: Vec<GgufTensorRecord>,
    extra: &[(&str, GgufValue)],
    region: Box<dyn MappedRegionServiceInterface>,
) -> Result<TargetFileService, AppError> {
    let mut metadata = TargetFileManifestMock::metadata();
    let vocabulary = [
        ("tokenizer.ggml.tokens", strings(&["a", "b", "c"])),
        ("tokenizer.ggml.token_type", GgufValue::Array(vec![GgufValue::U64(1), GgufValue::U64(3), GgufValue::U64(4)])),
        ("tokenizer.ggml.merges", strings(&["a b"])),
    ];
    for (key, value) in vocabulary.into_iter().chain(extra.iter().cloned()) {
        metadata.insert(key.to_owned(), value);
    }
    let layout = GgufLayout::new(metadata, records, 0);
    let mut files = MockFilesService::new();
    files.expect_list_sorted().with(eq(folder())).times(1).return_once(|_| Ok(vec![shard()]));
    let mut mmap = MockMmapService::new();
    mmap.expect_open().with(eq(shard())).times(1).return_once(move |_| Ok(region));
    let mut adapter = MockGgufInfrastructure::new();
    adapter.expect_read().times(1).return_once(move |_| Ok(layout));
    let gguf: Arc<dyn GgufServiceInterface> = Arc::new(GgufService::new(Arc::new(adapter), Arc::new(files), Arc::new(mmap)));
    TargetFileService::open(gguf.as_ref(), &ModelConfigService::new(Arc::clone(&gguf)), &folder())
}

/// The target file over `tensors`, with the advice its shard receives.
fn open(tensors: (Vec<GgufTensorRecord>, Vec<u8>), extra: &[(&str, GgufValue)]) -> (Result<TargetFileService, AppError>, MappedRegionAdvice) {
    let (records, bytes) = tensors;
    let region = MappedRegionMock::new(bytes);
    let advice = region.advice();
    (open_over(records, extra, Box::new(region)), advice)
}

/// A mapped shard whose system refuses every advice.
struct RefusingRegion(Vec<u8>);

impl MappedRegionServiceInterface for RefusingRegion {
    fn bytes(&self) -> &[u8] {
        &self.0
    }

    fn will_need(&self, range: Range<usize>) -> Result<(), AppError> {
        Err(AppError::new(TEST_FAILED, format!("advice refused on {range:?}")))
    }
}

fn target() -> TargetFileService {
    open(tensors(&[]), &[]).0.unwrap()
}

fn failure(tensors: (Vec<GgufTensorRecord>, Vec<u8>), extra: &[(&str, GgufValue)]) -> (ErrorCode, String) {
    let error = open(tensors, extra).0.err().unwrap();
    (error.code(), error.report_inline())
}

#[test]
fn open_keeps_the_trunk_and_head_tensors_in_name_order() {
    let target = target();
    let names: Vec<&str> = target.tensors().iter().map(TensorRef::name).collect();
    assert_eq!(names, ["blk.0.attn_norm.weight", "blk.0.ffn_up_exps.weight", "output.weight"]);
    assert_eq!(target.every_tensor().len(), 6);
    let output = target.tensor("output.weight").unwrap();
    assert_eq!((output.format(), output.dims(), output.is_matrix(), output.range().len()), (GgmlType::Q8_0, &[256, 2][..], true, 544));
    assert_eq!(target.config().vocab(), 3);
}

#[test]
fn a_tensor_of_an_unknown_type_fails_with_v1_s_text() {
    let failure = failure(tensors(&[("blk.0.attn_norm.weight", 99, &[4], vec![0; 16])]), &[]);
    let text = "invalid GGUF file model/m.gguf: tensor blk.0.attn_norm.weight: unsupported GGML tensor type 99";
    assert_eq!(failure, (TARGET_FILE_TENSOR_INVALID, text.to_owned()));
}

#[test]
fn a_row_of_part_of_a_block_fails_instead_of_v1_s_panic() {
    let failure = failure(tensors(&[("output.weight", Q8_0, &[100, 2], vec![0; 544])]), &[]);
    let text = "invalid GGUF file model/m.gguf: tensor output.weight: a row holds whole quantization blocks";
    assert_eq!(failure, (TARGET_FILE_TENSOR_INVALID, text.to_owned()));
}

#[test]
fn a_tensor_past_the_end_of_its_file_fails_with_v1_s_text() {
    let failure = failure(tensors(&[("zz.weight", F32, &[4, 2], vec![0; 16])]), &[]);
    let text = "invalid GGUF file model/m.gguf: tensor zz.weight runs past the end of the file";
    assert_eq!(failure, (TARGET_FILE_TENSOR_INVALID, text.to_owned()));
}

#[test]
fn a_vocabulary_of_non_strings_fails_with_v1_s_text() {
    let failure = failure(tensors(&[]), &[("tokenizer.ggml.merges", GgufValue::Array(vec![GgufValue::U64(1)]))]);
    assert_eq!(failure, (TARGET_FILE_VOCABULARY_INVALID, "tokenizer.ggml.merges holds a non-string".to_owned()));
}

#[test]
fn the_vocabulary_comes_from_the_tokenizer_keys() {
    let target = target();
    let vocabulary = target.vocabulary();
    assert_eq!(
        (vocabulary.model(), vocabulary.pre(), vocabulary.tokens(), vocabulary.types()),
        ("gpt2", "qwen4", &["a", "b", "c"].map(str::to_owned)[..], &[1, 3, 4][..])
    );
    assert_eq!((vocabulary.merges(), vocabulary.eos()), (&["a b".to_owned()][..], 248_046));
}

#[test]
fn a_missing_table_fails_with_its_name() {
    let (mut records, bytes) = tensors(&[]);
    records.retain(|record| record.name() != "per_layer_token_embd.weight");
    let failure = failure((records, bytes), &[]);
    assert_eq!(failure, (TARGET_FILE_TENSOR_MISSING, "missing tensor per_layer_token_embd.weight".to_owned()));
}

#[test]
fn embedding_and_ple_rows_read_their_tables() {
    let target = target();
    let mut row = [0.0f32; 4];
    target.embedding_row(2, &mut row).unwrap();
    assert_eq!(row, [108.0, 109.0, 110.0, 111.0]);
    let mut rows = [0.0f32; 4];
    target.ple_rows(&[4, 1], &mut rows).unwrap();
    assert_eq!(rows, [8.0, 9.0, 2.0, 3.0]);
    assert_eq!(target.embedding_row(3, &mut row).err().unwrap().code(), TARGET_FILE_TENSOR_INVALID);
    assert_eq!(target.ple_rows(&[1], &mut rows).err().unwrap().code(), TARGET_FILE_TENSOR_INVALID);
}

#[test]
fn prefetch_advises_the_embedding_row_and_the_ple_rows() {
    let (target, advice) = open(tensors(&[]), &[]);
    target.unwrap().prefetch(1, &[0, 3]).unwrap();
    // token_embd holds rows of 16 bytes from 0, per_layer_token_embd rows of 8 bytes from 48.
    let expected = [(16..32, MapAdvice::WillNeed), (48..56, MapAdvice::WillNeed), (72..80, MapAdvice::WillNeed)];
    assert_eq!(*advice.lock().unwrap(), expected);
}

#[test]
fn a_refused_advice_fails_instead_of_v1_s_silence() {
    let (records, bytes) = tensors(&[]);
    let target = open_over(records, &[], Box::new(RefusingRegion(bytes))).unwrap();
    assert_eq!(target.prefetch(1, &[0]), Err(AppError::new(TEST_FAILED, "advice refused on 16..32")));
}

#[test]
fn dequantize_converts_a_whole_tensor() {
    let target = target();
    let norm = target.tensor("blk.0.attn_norm.weight").unwrap().clone();
    let mut values = [0.0f32; 4];
    target.dequantize(&norm, &mut values).unwrap();
    assert_eq!(values, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(target.dequantize(&norm, &mut [0.0; 3]).err().unwrap().code(), TARGET_FILE_TENSOR_INVALID);
}

/// The column layout of `rows` rows of 256 `Q8_0` weights, laid out from `bytes` directly.
fn expected_repack(bytes: &[u8], rows: &[usize]) -> Vec<u32> {
    let layout = ColumnMatrix::of(GgmlType::Q8_0).unwrap();
    let (words, _) = layout.planes(rows.len(), 256);
    let mut codes = vec![0u32; words];
    layout.repack(256, rows.len(), |r| &bytes[rows[r] * 272..][..272], &mut codes, &mut []);
    codes
}

#[test]
fn repack_lays_out_all_rows_an_expert_or_chosen_rows() {
    let target = target();
    let output = target.tensor("output.weight").unwrap().clone();
    let experts = target.tensor("blk.0.ffn_up_exps.weight").unwrap().clone();
    let (output_bytes, expert_bytes) = (GgmlType::quantize_q8_0(&matrix_values(1)), GgmlType::quantize_q8_0(&matrix_values(3)));
    let words = ColumnMatrix::of(GgmlType::Q8_0).unwrap().planes(2, 256).0;
    let mut codes = vec![0u32; words];
    target.repack(&output, RowSelection::All, &mut codes, &mut []).unwrap();
    assert_eq!(codes, expected_repack(&output_bytes, &[0, 1]));
    let mut codes = vec![0u32; words];
    target.repack(&experts, RowSelection::Expert(1), &mut codes, &mut []).unwrap();
    assert_eq!(codes, expected_repack(&expert_bytes, &[1]));
    let mut codes = vec![0u32; words];
    target.repack(&output, RowSelection::Rows(&[1]), &mut codes, &mut []).unwrap();
    assert_eq!(codes, expected_repack(&output_bytes, &[1]));
}

#[test]
fn repack_refuses_planes_of_the_wrong_size_and_rows_past_the_tensor() {
    let target = target();
    let output = target.tensor("output.weight").unwrap().clone();
    let norm = target.tensor("blk.0.attn_norm.weight").unwrap().clone();
    let words = ColumnMatrix::of(GgmlType::Q8_0).unwrap().planes(2, 256).0;
    let mut codes = vec![0u32; words];
    let code = |result: Result<(), AppError>| result.err().unwrap().code();
    assert_eq!(code(target.repack(&output, RowSelection::All, &mut codes[1..], &mut [])), TARGET_FILE_TENSOR_INVALID);
    assert_eq!(code(target.repack(&output, RowSelection::Rows(&[2]), &mut codes, &mut [])), TARGET_FILE_TENSOR_INVALID);
    assert_eq!(code(target.repack(&norm, RowSelection::All, &mut codes, &mut [])), TARGET_FILE_TENSOR_INVALID);
}

#[test]
fn no_listed_row_of_a_matrix_without_rows_repacks_nothing() {
    let target = open(tensors(&[("output.weight", Q8_0, &[256, 0], Vec::new())]), &[]).0.unwrap();
    let output = target.tensor("output.weight").unwrap().clone();
    target.repack(&output, RowSelection::Rows(&[]), &mut [], &mut []).unwrap();
}

#[test]
fn rows_bytes_gives_a_range_of_rows() {
    let target = target();
    let table = target.tensor("per_layer_token_embd.weight").unwrap().clone();
    assert_eq!(target.rows_bytes(&table, 1, 2).unwrap(), floats((2..6).map(|v| v as f32)));
    assert_eq!(target.rows_bytes(&table, 4, 2).err().unwrap().code(), TARGET_FILE_TENSOR_INVALID);
    assert_eq!(target.bytes(&table).unwrap().len(), 40);
    assert_eq!(target.model().shards().len(), 1);
}
