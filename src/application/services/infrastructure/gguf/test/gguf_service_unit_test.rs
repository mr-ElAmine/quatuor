use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::files::test::files_mock::MockFilesService;
use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_KEY_MISSING;
use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_SHARD_INVALID;
use crate::application::services::infrastructure::gguf::gguf_error_code::GGUF_SHARD_MISSING;
use crate::application::services::infrastructure::gguf::gguf_service::GgufService;
use crate::application::services::infrastructure::gguf::test::gguf_mock::MockGgufInfrastructure;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MappedRegionMock;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MockMmapService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::model::model_gguf_types::GgufLayout;
use crate::domain::model::model_gguf_types::GgufModel;
use crate::domain::model::model_gguf_types::GgufShard;
use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::test::error_code_fixture::TEST_FAILED;

fn folder() -> FilePath {
    FilePath::new(PathBuf::from("model"))
}

fn shard(name: &str) -> FilePath {
    FilePath::new(PathBuf::from("model").join(name))
}

fn record(name: &str, dims: &[u64], offset: u64) -> GgufTensorRecord {
    GgufTensorRecord::new(name.to_owned(), dims.to_vec(), 0, offset)
}

fn metadata(entries: &[(&str, GgufValue)]) -> BTreeMap<String, GgufValue> {
    entries.iter().map(|(key, value)| ((*key).to_owned(), value.clone())).collect()
}

/// A service over the given shards: each file maps to one byte of its index, and the reader gives its layout.
fn service(names: &[&str], layouts: Vec<Result<GgufLayout, AppError>>) -> GgufService {
    let listed: Vec<FilePath> = names.iter().map(|name| shard(name)).collect();
    let mut files = MockFilesService::new();
    files.expect_list_sorted().with(eq(folder())).times(1).return_once(move |_| Ok(listed));
    let mut mmap = MockMmapService::new();
    let mut adapter = MockGgufInfrastructure::new();
    let shards = names.iter().filter(|name| shard(name).has_extension("gguf"));
    for ((index, name), layout) in shards.enumerate().zip(layouts) {
        let byte = u8::try_from(index).unwrap();
        mmap.expect_open().with(eq(shard(name))).times(1).return_once(move |_| Ok(Box::new(MappedRegionMock::new(vec![byte]))));
        adapter.expect_read().withf(move |bytes| bytes == [byte]).times(1).return_once(move |_| layout);
    }
    GgufService::new(Arc::new(adapter), Arc::new(files), Arc::new(mmap))
}

fn failure(result: Result<GgufModel, AppError>) -> AppError {
    result.err().unwrap()
}

#[test]
fn open_reads_the_gguf_shards_of_the_folder_in_name_order_and_places_their_tensors() {
    let first = GgufLayout::new(metadata(&[("a", GgufValue::U64(1)), ("general.alignment", GgufValue::U64(64))]), vec![record("t0", &[4], 8)], 70);
    let second = GgufLayout::new(metadata(&[("a", GgufValue::U64(2)), ("b", GgufValue::Bool(true))]), vec![record("t1", &[4, 2], 16)], 10);
    let model = service(&["a-1.gguf", "a-2.gguf", "notes.txt"], vec![Ok(first), Ok(second)]).open(&folder()).unwrap();
    // A later shard keeps the earlier value of a key; the first shard's alignment places the second shard's data.
    assert_eq!(model.key_values(), &metadata(&[("a", GgufValue::U64(1)), ("b", GgufValue::Bool(true)), ("general.alignment", GgufValue::U64(64))]));
    let expected = [record("t0", &[4], 8).place(0, 128).unwrap(), record("t1", &[4, 2], 16).place(1, 64).unwrap()];
    assert_eq!(model.tensors().values().cloned().collect::<Vec<_>>(), expected);
    assert_eq!(model.tensors()["t1"].offset(), 80);
    let paths: Vec<&FilePath> = model.shards().iter().map(GgufShard::path).collect();
    assert_eq!(paths, [&shard("a-1.gguf"), &shard("a-2.gguf")]);
}

#[test]
fn the_data_section_is_aligned_to_32_bytes_when_no_shard_gives_an_alignment() {
    let layout = GgufLayout::new(BTreeMap::new(), vec![record("t", &[1], 0)], 33);
    let model = service(&["m.gguf"], vec![Ok(layout)]).open(&folder()).unwrap();
    assert_eq!(model.tensors()["t"].offset(), 64);
}

#[test]
fn a_folder_without_gguf_shard_fails() {
    let error = failure(service(&["notes.txt"], Vec::new()).open(&folder()));
    assert_eq!(error.code(), GGUF_SHARD_MISSING);
    assert_eq!(error.report_block(), "Error: no .gguf file in model");
}

#[test]
fn a_reader_failure_names_the_shard_file() {
    let error = failure(service(&["m.gguf"], vec![Err(AppError::new(TEST_FAILED, "unexpected end of file"))]).open(&folder()));
    assert_eq!(error.code(), GGUF_SHARD_INVALID);
    assert_eq!(error.report_block(), "Error: invalid GGUF file model/m.gguf\n\nCaused by:\n    unexpected end of file");
}

#[test]
fn a_tensor_without_dimension_fails_its_shard() {
    let layout = GgufLayout::new(BTreeMap::new(), vec![record("t", &[], 0)], 0);
    let error = failure(service(&["m.gguf"], vec![Ok(layout)]).open(&folder()));
    assert_eq!(error.report_block(), "Error: invalid GGUF file model/m.gguf\n\nCaused by:\n    tensor t has no dimension");
}

#[test]
fn a_tensor_in_two_shards_fails_the_second() {
    let first = GgufLayout::new(BTreeMap::new(), vec![record("t", &[1], 0)], 0);
    let second = GgufLayout::new(BTreeMap::new(), vec![record("t", &[1], 0)], 0);
    let error = failure(service(&["a.gguf", "b.gguf"], vec![Ok(first), Ok(second)]).open(&folder()));
    assert_eq!(error.report_block(), "Error: invalid GGUF file model/b.gguf\n\nCaused by:\n    tensor t appears twice");
}

#[test]
fn an_offset_past_u64_runs_past_the_end_of_the_file() {
    let layout = GgufLayout::new(BTreeMap::new(), vec![record("t", &[1], u64::MAX)], 1);
    let error = failure(service(&["m.gguf"], vec![Ok(layout)]).open(&folder()));
    assert_eq!(error.report_block(), "Error: invalid GGUF file model/m.gguf\n\nCaused by:\n    tensor t runs past the end of the file");
}

#[test]
fn a_zero_alignment_fails_instead_of_dividing_by_zero() {
    let layout = GgufLayout::new(metadata(&[("general.alignment", GgufValue::U64(0))]), Vec::new(), 1);
    let error = failure(service(&["m.gguf"], vec![Ok(layout)]).open(&folder()));
    assert_eq!(error.report_block(), "Error: invalid GGUF file model/m.gguf\n\nCaused by:\n    no data section starts at a multiple of 0");
}

#[test]
fn a_split_that_declares_another_tensor_count_fails() {
    let layout = GgufLayout::new(metadata(&[("split.tensors.count", GgufValue::U64(3))]), vec![record("t", &[1], 0)], 0);
    let error = failure(service(&["m.gguf"], vec![Ok(layout)]).open(&folder()));
    assert_eq!(error.code(), GGUF_SHARD_INVALID);
    assert_eq!(error.report_block(), "Error: the shards hold 1 tensors, the split declares 3");
}

fn model(entries: &[(&str, GgufValue)]) -> GgufModel {
    GgufModel::new(Vec::new(), metadata(entries), BTreeMap::new())
}

fn getters() -> GgufService {
    GgufService::new(Arc::new(MockGgufInfrastructure::new()), Arc::new(MockFilesService::new()), Arc::new(MockMmapService::new()))
}

#[test]
fn the_metadata_getters_read_v1_s_conversions() {
    let model = model(&[
        ("count", GgufValue::I64(7)),
        ("eps", GgufValue::F64(0.5)),
        ("base", GgufValue::U64(3)),
        ("name", GgufValue::Str("qwen4".to_owned())),
        ("list", GgufValue::Array(vec![GgufValue::U64(1), GgufValue::I64(2)])),
    ]);
    let gguf = getters();
    assert_eq!(gguf.meta_u64(&model, "count"), Ok(7));
    assert_eq!(gguf.meta_f64(&model, "eps"), Ok(0.5));
    assert_eq!(gguf.meta_f64(&model, "base"), Ok(3.0));
    assert_eq!(gguf.meta_str(&model, "name"), Ok("qwen4".to_owned()));
    assert_eq!(gguf.meta_u64_array(&model, "list"), Ok(vec![1, 2]));
}

#[test]
fn a_missing_or_mistyped_key_fails_with_v1_s_text() {
    let model = model(&[("negative", GgufValue::I64(-1)), ("mixed", GgufValue::Array(vec![GgufValue::U64(1), GgufValue::Str("x".to_owned())]))]);
    let gguf = getters();
    let failures = [
        (gguf.meta_u64(&model, "negative").err(), "missing integer metadata negative"),
        (gguf.meta_f64(&model, "mixed").err(), "missing number metadata mixed"),
        (gguf.meta_str(&model, "absent").err(), "missing string metadata absent"),
        (gguf.meta_u64_array(&model, "negative").err(), "missing array metadata negative"),
        (gguf.meta_u64_array(&model, "mixed").err(), "mixed holds a non-integer"),
    ];
    for (error, text) in failures {
        let error = error.unwrap();
        assert_eq!((error.code(), error.report_inline()), (GGUF_KEY_MISSING, text.to_owned()));
    }
}
