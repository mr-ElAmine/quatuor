use crate::domain::interface::infrastructure::tensor_file_infrastructure_interface::TensorFileInfrastructureInterface;
use crate::domain::model::model_tensor_file_types::TensorFileTensor;
use crate::infrastructure::tensor_file::safetensors::safetensors_infrastructure::SafetensorsInfrastructure;
use crate::infrastructure::tensor_file::tensor_file_error_code::TENSOR_FILE_INVALID;

/// A safetensors file: the header length, the JSON header, then the data.
fn file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

#[test]
fn read_gives_each_tensor_in_name_order_with_its_bytes_in_the_file() {
    let header =
        r#"{"__metadata__":{"format":"pt"},"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1,1],"data_offsets":[4,8]}}"#;
    let start = 8 + header.len();
    let layout = SafetensorsInfrastructure.read(&file(header, &[0; 8])).unwrap();
    assert_eq!(layout.tensors().keys().collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(layout.tensors()["a"], TensorFileTensor::new("F32".to_owned(), vec![1, 1], start + 4..start + 8));
    assert_eq!(layout.tensors()["b"], TensorFileTensor::new("BF16".to_owned(), vec![2], start..start + 4));
}

#[test]
fn a_header_that_is_not_json_fails_with_the_library_cause() {
    let error = SafetensorsInfrastructure.read(&file("{not json", &[])).err().unwrap();
    assert_eq!(error.code(), TENSOR_FILE_INVALID);
    assert!(error.report_inline().starts_with("invalid safetensors header: invalid JSON in header: "), "{}", error.report_inline());
}
