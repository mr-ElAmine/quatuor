use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::mmap::test::mmap_mock::MappedRegionMock;
use crate::application::services::infrastructure::mmap::test::mmap_mock::MockMmapService;
use crate::application::services::infrastructure::tensor_file::tensor_file_error_code::TENSOR_FILE_TENSOR_MISSING;
use crate::application::services::infrastructure::tensor_file::tensor_file_error_code::TENSOR_FILE_TYPE_INVALID;
use crate::application::services::infrastructure::tensor_file::tensor_file_service::TensorFileService;
use crate::application::services::infrastructure::tensor_file::test::tensor_file_mock::MockTensorFileInfrastructure;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::tensor_file_service_interface::TensorFileServiceInterface;
use crate::domain::model::model_tensor_file_types::TensorFileLayout;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;

fn path() -> FilePath {
    FilePath::new(PathBuf::from("draft/model.safetensors"))
}

fn tensor(dtype: &str, shape: &[usize], start: usize, end: usize) -> TensorFileTensor {
    TensorFileTensor::new(dtype.to_owned(), shape.to_vec(), start..end)
}

/// A service whose file holds the bytes 0 to 9 and whose reader gives these tensors.
fn service(tensors: &[(&str, TensorFileTensor)]) -> TensorFileService {
    let layout = TensorFileLayout::new(tensors.iter().map(|(name, tensor)| ((*name).to_owned(), tensor.clone())).collect::<BTreeMap<_, _>>());
    let mut mmap = MockMmapService::new();
    mmap.expect_open().with(eq(path())).times(1).return_once(|_| Ok(Box::new(MappedRegionMock::new((0..10).collect()))));
    let mut adapter = MockTensorFileInfrastructure::new();
    adapter.expect_read().withf(|bytes| bytes == (0..10).collect::<Vec<u8>>()).times(1).return_once(move |_| Ok(layout));
    TensorFileService::new(Arc::new(adapter), Arc::new(mmap))
}

#[test]
fn open_maps_the_file_and_gives_its_tensors_in_name_order() {
    let tensors = service(&[("b", tensor("BF16", &[2], 2, 6)), ("a", tensor("BF16", &[1, 1], 8, 10))]);
    let file = tensors.open(&path()).unwrap();
    assert_eq!(file.tensors().keys().collect::<Vec<_>>(), ["a", "b"]);
    let b = tensors.tensor(&file, "b").unwrap();
    assert_eq!((b.shape(), file.bytes(&b)), (&[2][..], &[2, 3, 4, 5][..]));
}

#[test]
fn a_tensor_that_is_not_bfloat16_fails_with_v1_s_text() {
    let error = service(&[("a", tensor("BF16", &[1], 0, 2)), ("b", tensor("F32", &[1], 2, 6))]).open(&path()).err().unwrap();
    assert_eq!((error.code(), error.report_inline()), (TENSOR_FILE_TYPE_INVALID, "tensor b is F32, expected BF16".to_owned()));
}

#[test]
fn a_missing_tensor_fails_with_v1_s_text() {
    let tensors = service(&[("a", tensor("BF16", &[1], 0, 2))]);
    let file = tensors.open(&path()).unwrap();
    let error = tensors.tensor(&file, "candidate_selector.predecessor_codebook").err().unwrap();
    assert_eq!((error.code(), error.report_inline()), (TENSOR_FILE_TENSOR_MISSING, "missing tensor candidate_selector.predecessor_codebook".to_owned()));
}
