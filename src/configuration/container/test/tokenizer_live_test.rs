use crate::configuration::container::app_container::AppContainer;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::test::digest_fixture::digest_hex;
use crate::test::live_models_fixture::LiveModels;

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;

#[test]
#[ignore = "real models: make live"]
fn every_decoded_id_and_both_prompt_modes_match_the_v1_byte_streams() {
    let file = AppContainer::build().legacy().target_file(LiveModels::read().target()).unwrap();
    let vocabulary = file.vocabulary();
    let tokenizer = AppContainer::tokenizer(vocabulary).unwrap();
    let mut raw = Sha256::new();
    for id in 0..vocabulary.tokens().len() as u32 {
        let bytes = tokenizer.decode(&[id], true);
        raw.update((bytes.len() as u32).to_le_bytes());
        raw.update(&bytes);
    }
    assert_eq!(digest_hex(raw), "7a0e612475366f8d368dbfee6a0a01336f1059e71fa98d91300eb62abd996a64");
    let prompts: Value = serde_json::from_slice(&fs::read("tests/recordings/v1/prompts.json").unwrap()).unwrap();
    let mut texts = vec![];
    for scenario in prompts["scenarios"].as_object().unwrap().values() {
        if let Some(rows) = scenario["prompts"].as_array() {
            for ids in rows {
                let ids: Vec<u32> = serde_json::from_value(ids.clone()).unwrap();
                texts.push(String::from_utf8(tokenizer.decode(&ids, true)).unwrap());
            }
        }
    }
    assert_eq!(texts.len(), 28);
    let special: Vec<&str> = vocabulary.tokens().iter().zip(vocabulary.types()).filter_map(|(text, ty)| matches!(ty, 3 | 4).then_some(text.as_str())).collect();
    let patterns: Vec<String> = serde_json::from_slice(&fs::read("tests/fixtures/tokenizer-patterns.json").unwrap()).unwrap();
    for i in 0..2000 {
        let a = &patterns[i % 10];
        let b = &patterns[(i / 10) % 10];
        texts.push(format!("{i} {a}\n{b}{}<>👋  ", special[i % special.len()]));
    }
    let mut cases = Vec::new();
    for special in [true, false] {
        for text in &texts {
            cases.push((text, special, tokenizer.encode(text, special).unwrap()));
        }
    }
    assert_eq!(digest_hex(Sha256::new().chain_update(serde_json::to_vec(&cases).unwrap())), "866c105a2d14806f673781ee6bcaedf553966a83cfc4a0a272e0070ec6956ca7");
}
