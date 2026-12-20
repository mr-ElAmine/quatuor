use crate::domain::serving::serving_types::Event;
#[test]
fn keeps_an_unfinished_sequence() {
    let mut bytes = "é".as_bytes()[..1].to_vec();
    bytes.splice(0..0, b"ab".iter().copied());
    assert_eq!(Event::utf8_prefix(&mut bytes), "ab");
    assert_eq!(bytes, vec![0xC3]);
    bytes.push(0xA9);
    assert_eq!(Event::utf8_prefix(&mut bytes), "é");
    assert_eq!(bytes, [] as [u8; 0]);
}

#[test]
fn replaces_an_invalid_sequence() {
    let mut bytes = vec![b'a', 0xFF, b'b'];
    assert_eq!(Event::utf8_prefix(&mut bytes), "a\u{FFFD}b");
    assert_eq!(bytes, [] as [u8; 0]);
}
