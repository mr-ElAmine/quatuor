use serde_json::{Value, json};

use crate::http::load_command::LoadCommand;
use crate::http::tools_command::ToolsCommand;

fn reference() -> Value {
    let mut wave = json!({"response_sha256":vec!["abc";16],"prompt_lengths":vec![30;16],"cached_lengths":vec![10;16],
        "generated_tokens":128,"prompt_tokens":480,"seconds":5.0});
    wave["rewind"] = wave.clone();
    wave["warmup_sha256"] = json!(vec!["warm"; 8]);
    wave
}

#[test]
fn response_identity_ignores_timing_but_checks_each_wave_and_agent() {
    let expected = reference();
    let mut actual = expected.clone();
    actual["seconds"] = json!(6.0);
    LoadCommand::compare(&mut actual, &expected, true).unwrap();
    for path in [
        "/warmup_sha256/1",
        "/response_sha256/12",
        "/rewind/response_sha256/15",
        "/prompt_lengths/7",
        "/rewind/cached_lengths/0",
        "/generated_tokens",
        "/rewind/prompt_tokens",
    ] {
        let mut changed = actual.clone();
        *changed.pointer_mut(path).unwrap() = Value::Null;
        assert!(LoadCommand::compare(&mut changed, &expected, true).is_err(), "{path}");
    }
    actual["rewind"]["response_sha256"][5] = json!("changed");
    assert!(LoadCommand::compare(&mut actual, &expected, true).is_err());
    assert_eq!(actual["rewind"]["different_requests"], json!([5]));
    LoadCommand::compare(&mut actual, &expected, false).unwrap();
}

#[test]
fn a_truncated_wave_cannot_pass_even_as_its_own_reference() {
    let mut row = reference();
    row["cached_lengths"] = json!(vec![0; 15]);
    let original = row.clone();
    assert!(LoadCommand::compare(&mut row, &original, false).is_err());
}

#[test]
fn function_calls_need_unique_ids_and_json_arguments() {
    let call = |id: &str| json!({"id":id,"type":"function","function":{"name":"get_temperature","arguments":"{\"city\":\"Paris\"}"}});
    assert_eq!(ToolsCommand::cities(&json!([call("a")])).unwrap(), ["Paris"]);
    assert!(ToolsCommand::cities(&json!([call("a"), call("a")])).is_err());
    let mut invalid = call("b");
    invalid["function"]["arguments"] = json!({"city":"Paris"});
    assert!(ToolsCommand::cities(&json!([invalid])).is_err());
}
