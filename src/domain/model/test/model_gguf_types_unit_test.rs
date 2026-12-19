use rstest::rstest;

use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::domain::model::model_gguf_types::GgufValue;

#[rstest]
#[case(GgufValue::U64(5), Some(5))]
#[case(GgufValue::I64(5), Some(5))]
#[case(GgufValue::I64(-1), None)]
#[case(GgufValue::F64(5.0), None)]
#[case(GgufValue::Str("5".to_owned()), None)]
fn as_u64_reads_unsigned_and_non_negative_signed_integers(#[case] value: GgufValue, #[case] expected: Option<u64>) {
    assert_eq!(value.as_u64(), expected);
}

#[rstest]
#[case(GgufValue::F64(0.5), Some(0.5))]
#[case(GgufValue::U64(3), Some(3.0))]
#[case(GgufValue::I64(-2), Some(-2.0))]
#[case(GgufValue::Bool(true), None)]
fn as_f64_reads_floats_and_integers(#[case] value: GgufValue, #[case] expected: Option<f64>) {
    assert_eq!(value.as_f64(), expected);
}

#[test]
fn as_str_and_as_array_read_only_their_variant() {
    let text = GgufValue::Str("qwen4".to_owned());
    let list = GgufValue::Array(vec![GgufValue::Bool(true)]);
    assert_eq!((text.as_str(), text.as_array()), (Some("qwen4"), None));
    assert_eq!((list.as_str(), list.as_array()), (None, Some(&[GgufValue::Bool(true)][..])));
}

#[test]
fn place_counts_the_offset_from_the_data_section_of_its_shard() {
    let tensor = GgufTensorRecord::new("w".to_owned(), vec![4], 0, 8).place(1, 64).unwrap();
    assert_eq!((tensor.name(), tensor.dims(), tensor.type_id(), tensor.shard(), tensor.offset()), ("w", &[4][..], 0, 1, 72));
    assert_eq!(GgufTensorRecord::new("w".to_owned(), vec![4], 0, u64::MAX).place(0, 1), None);
}
