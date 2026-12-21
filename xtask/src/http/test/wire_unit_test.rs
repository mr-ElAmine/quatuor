use crate::http::client_types::Client;
use crate::http::wire_command::WireCommand;
use std::path::Path;

#[test]
fn the_complete_corpus_has_valid_framing() {
    WireCommand::verify(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/http/v1"), false).unwrap();
}

#[test]
fn lengths_and_chunk_boundaries_are_checked_before_masking() {
    let wire = WireCommand::new().unwrap();
    assert!(wire.normalize(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nab", false).is_err());
    assert!(wire.normalize(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\na\r\n0\r\n\r\n", false).is_err());
    assert!(wire.normalize(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n", true).is_ok());
}

#[test]
fn a_stream_must_end_once_and_must_not_hide_errors() {
    for data in ["data: {}\n", "data: [DONE]\ndata: {}\n", "data: {\"error\":{}}\ndata: [DONE]\n"] {
        assert!(Client::events(data.as_bytes(), |_| Ok(())).is_err());
    }
    Client::events(b"data: {}\n\ndata: [DONE]\n".as_slice(), |_| Ok(())).unwrap();
}
