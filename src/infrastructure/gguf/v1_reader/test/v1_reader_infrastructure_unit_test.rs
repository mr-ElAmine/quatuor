use std::collections::BTreeMap;
use std::fs;

use rstest::rstest;

use crate::domain::app_error::error_code_types::ErrorCode;
use crate::domain::interface::infrastructure::gguf_infrastructure_interface::GgufInfrastructureInterface;
use crate::domain::model::model_gguf_types::GgufLayout;
use crate::domain::model::model_gguf_types::GgufTensorRecord;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::infrastructure::gguf::gguf_error_code::GGUF_FORMAT_INVALID;
use crate::infrastructure::gguf::gguf_error_code::GGUF_MAGIC_INVALID;
use crate::infrastructure::gguf::v1_reader::v1_reader_infrastructure::V1ReaderInfrastructure;

/// The first 4 KB of the first target shard: the metadata stops in the middle.
const TRUNCATED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gguf-truncated/truncated.gguf");

/// GGUF bytes, written field by field in little-endian order.
#[derive(Default)]
struct Bytes(Vec<u8>);

impl Bytes {
    fn header(version: u32, tensors: u64, entries: u64) -> Self {
        Self(b"GGUF".to_vec()).u32(version).u64(tensors).u64(entries)
    }

    fn raw(mut self, bytes: &[u8]) -> Self {
        self.0.extend_from_slice(bytes);
        self
    }

    fn u32(self, value: u32) -> Self {
        self.raw(&value.to_le_bytes())
    }

    fn u64(self, value: u64) -> Self {
        self.raw(&value.to_le_bytes())
    }

    fn text(self, text: &[u8]) -> Self {
        self.u64(u64::try_from(text.len()).unwrap()).raw(text)
    }

    fn entry(self, key: &str, kind: u32, value: &[u8]) -> Self {
        self.text(key.as_bytes()).u32(kind).raw(value)
    }
}

fn values(values: &[GgufValue]) -> GgufValue {
    GgufValue::Array(values.to_vec())
}

#[test]
fn every_metadata_type_and_tensor_record_reads_as_v1_read_it() {
    let strings = Bytes::default().u32(8).u64(2).text(b"x").text(b"y").0;
    let nested = Bytes::default().u32(9).u64(2).u32(0).u64(2).raw(&[1, 2]).u32(0).u64(0).0;
    let bytes = Bytes::header(3, 2, 17)
        .entry("k00", 0, &[200])
        .entry("k01", 1, &(-5i8).to_le_bytes())
        .entry("k02", 2, &60_000u16.to_le_bytes())
        .entry("k03", 3, &(-300i16).to_le_bytes())
        .entry("k04", 4, &4_000_000_000u32.to_le_bytes())
        .entry("k05", 5, &(-70_000i32).to_le_bytes())
        .entry("k06", 6, &0.25f32.to_le_bytes())
        .entry("k07", 7, &[2])
        .entry("k08", 8, &Bytes::default().text(b"a\xffb").0)
        .entry("k09", 9, &strings)
        .entry("k10", 10, &u64::MAX.to_le_bytes())
        .entry("k11", 11, &(-1i64).to_le_bytes())
        .entry("k12", 12, &1.5f64.to_le_bytes())
        .entry("k13", 9, &nested)
        .entry("k14", 9, &Bytes::default().u32(99).u64(0).0)
        .entry("k15", 9, &Bytes::default().u32(7).u64(2).raw(&[0, 1]).0)
        .entry("k00", 0, &[1])
        .text(b"w")
        .u32(2)
        .u64(256)
        .u64(4)
        .u32(12)
        .u64(0)
        .text(b"v")
        .u32(1)
        .u64(8)
        .u32(0)
        .u64(1024)
        .0;
    let metadata: BTreeMap<String, GgufValue> = [
        ("k00", GgufValue::U64(200)),
        ("k01", GgufValue::I64(-5)),
        ("k02", GgufValue::U64(60_000)),
        ("k03", GgufValue::I64(-300)),
        ("k04", GgufValue::U64(4_000_000_000)),
        ("k05", GgufValue::I64(-70_000)),
        ("k06", GgufValue::F64(0.25)),
        ("k07", GgufValue::Bool(true)),
        ("k08", GgufValue::Str("a\u{fffd}b".to_owned())),
        ("k09", values(&[GgufValue::Str("x".to_owned()), GgufValue::Str("y".to_owned())])),
        ("k10", GgufValue::U64(u64::MAX)),
        ("k11", GgufValue::I64(-1)),
        ("k12", GgufValue::F64(1.5)),
        ("k13", values(&[values(&[GgufValue::U64(1), GgufValue::U64(2)]), values(&[])])),
        ("k14", values(&[])),
        ("k15", values(&[GgufValue::Bool(false), GgufValue::Bool(true)])),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect();
    let tensors = vec![GgufTensorRecord::new("w".to_owned(), vec![256, 4], 12, 0), GgufTensorRecord::new("v".to_owned(), vec![8], 0, 1024)];
    let end = u64::try_from(bytes.len()).unwrap();
    assert_eq!(V1ReaderInfrastructure.read(&bytes), Ok(GgufLayout::new(metadata, tensors, end)));
}

#[rstest]
#[case::short(b"GGU".to_vec(), GGUF_FORMAT_INVALID, "unexpected end of file")]
#[case::magic(b"GGML\x03\0\0\0".to_vec(), GGUF_MAGIC_INVALID, "not a GGUF file")]
#[case::version(Bytes::header(2, 0, 0).0, GGUF_FORMAT_INVALID, "unsupported GGUF version 2")]
#[case::kind(Bytes::header(3, 0, 1).entry("k", 13, &[]).0, GGUF_FORMAT_INVALID, "unknown metadata type 13")]
#[case::element(Bytes::header(3, 0, 1).entry("k", 9, &Bytes::default().u32(99).u64(1).0).0, GGUF_FORMAT_INVALID, "unknown metadata type 99")]
#[case::entries(Bytes::header(3, 0, 1).0, GGUF_FORMAT_INVALID, "unexpected end of file")]
#[case::text(Bytes::header(3, 0, 1).u64(u64::MAX).0, GGUF_FORMAT_INVALID, "unexpected end of file")]
#[case::byte_array(Bytes::header(3, 0, 1).entry("k", 9, &Bytes::default().u32(0).u64(1 << 60).0).0, GGUF_FORMAT_INVALID, "unexpected end of file")]
#[case::tensor_count(Bytes::header(3, u64::MAX, 0).0, GGUF_FORMAT_INVALID, "unexpected end of file")]
#[case::tensor(Bytes::header(3, 1, 0).text(b"w").u32(2).u64(256).0, GGUF_FORMAT_INVALID, "unexpected end of file")]
fn a_header_that_does_not_read_fails_with_v1_s_text_alone(#[case] bytes: Vec<u8>, #[case] code: ErrorCode, #[case] text: &str) {
    let error = V1ReaderInfrastructure.read(&bytes).err().unwrap();
    assert_eq!((error.code(), error.report_block()), (code, format!("Error: {text}")));
}

#[test]
fn the_truncated_fixture_ends_too_early() {
    let error = V1ReaderInfrastructure.read(&fs::read(TRUNCATED).unwrap()).err().unwrap();
    assert_eq!((error.code(), error.report_block()), (GGUF_FORMAT_INVALID, "Error: unexpected end of file".to_owned()));
}
