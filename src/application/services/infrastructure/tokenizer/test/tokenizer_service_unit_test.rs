use crate::application::services::infrastructure::tokenizer::test::tokenizer_mock::PartialByteMock;
use crate::application::services::infrastructure::tokenizer::tokenizer_service::TokenizerService;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;

#[test]
fn the_service_keeps_incomplete_utf8_and_passes_both_flags() {
    let tok = TokenizerService::new(PartialByteMock);
    assert_eq!(tok.encode("end", true).unwrap(), [1]);
    assert_eq!(tok.encode("end", false).unwrap(), [0]);
    assert_eq!(tok.decode(&[94], true), [0xa1]);
    assert_eq!(tok.decode(&[94], false), [] as [u8; 0]);
    assert_eq!(tok.token_id("end"), Some(tok.eos()));
}
