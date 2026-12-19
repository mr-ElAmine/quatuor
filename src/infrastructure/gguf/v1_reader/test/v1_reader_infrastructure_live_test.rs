use std::fs::File;
use std::io::Read;

use crate::domain::interface::infrastructure::gguf_infrastructure_interface::GgufInfrastructureInterface;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::infrastructure::gguf::v1_reader::v1_reader_infrastructure::V1ReaderInfrastructure;
use crate::test::live_models_fixture::LiveModels;

/// The bytes read from the start of each shard: its whole header, without its tensor data.
const HEADER_BYTES: u64 = 16 << 20;

/// Each target shard: its keys, its tensor records and the end of its header, as V1's reader gave them at the S7a gate.
const SHARDS: [(usize, usize, u64); 2] = [(70, 911, 11_006_548), (3, 1, 173)];

#[test]
#[ignore = "real model files: make live"]
fn the_target_shards_read_as_at_the_gate() {
    let shards = LiveModels::read().target_shards();
    assert_eq!(shards.len(), SHARDS.len());
    for (path, (keys, records, header_end)) in shards.iter().zip(SHARDS) {
        let mut header = Vec::new();
        File::open(path).unwrap().take(HEADER_BYTES).read_to_end(&mut header).unwrap();
        let (metadata, tensors, end) = V1ReaderInfrastructure.read(&header).unwrap().into_parts();
        assert_eq!((metadata.len(), tensors.len(), end), (keys, records, header_end), "{}", path.display());
        assert_eq!(metadata.get("split.count"), Some(&GgufValue::U64(2)), "{}", path.display());
    }
}
