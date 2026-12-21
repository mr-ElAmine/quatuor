use std::collections::BTreeMap;

use crate::application::services::infrastructure::tokenizer::test::tokenizer_mock::TokenizerPromptsMock;
use crate::application::services::text::chat_template::chat_template_service::{ChatTemplateService, ToolDecoder};
use crate::domain::serving::serving_types::Event;
use crate::domain::text::chat_types::{Effort, Message, Role};

#[test]
fn calls_are_visible_only_after_reasoning_and_a_matching_close() {
    let ids = BTreeMap::from([("<tool_call>".to_owned(), 1), ("</tool_call>".to_owned(), 2), ("</think>".to_owned(), 3)]);
    let tok = TokenizerPromptsMock::new(BTreeMap::new(), ids, 4);
    let mut decoder = ToolDecoder::new(&tok, Effort::High, true).unwrap();
    let mut pending = Vec::new();
    assert_eq!(decoder.stop(), None);
    for token in [1, 2, 3, 1] {
        assert!(decoder.push(&tok, token, &mut pending).is_none());
    }
    assert!(decoder.unfinished());
    assert_eq!(decoder.stop(), Some(2));
    assert!(matches!(decoder.push(&tok, 2, &mut pending), Some(Event::Call(_))));
    assert!(!decoder.unfinished());
    assert!(matches!(decoder.push(&tok, 2, &mut pending), Some(Event::Error(_))));
}

#[test]
fn the_catalog_is_part_of_the_head_without_a_system_message() {
    let prompts = BTreeMap::from([("ask".to_owned(), vec![7]), ("weather".to_owned(), vec![5, 6])]);
    let tok = TokenizerPromptsMock::new(prompts, BTreeMap::new(), 4);
    let messages = [Message::new(Role::User, "ask")];
    let render = |tools| ChatTemplateService::conversation(&tok, &messages, Effort::Off, tools).unwrap();
    assert_eq!(render(""), (vec![7], 0));
    assert_eq!(render("weather"), (vec![5, 6, 7], 2));
}
