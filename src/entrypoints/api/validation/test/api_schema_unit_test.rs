use serde::Serialize;

use crate::domain::serving::serving_types::{Finish, Summary};
use crate::domain::text::chat_types::{Effort, Role};
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_chunk_schema::ChatCompletionChunkSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_request_schema::ChatCompletionRequestSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_response_schema::ChatCompletionResponseSchema;
use crate::entrypoints::api::routes::chat::chat_completion::validation::chat_completion_usage_schema::ChatCompletionUsageSchema;
use crate::entrypoints::api::routes::models::model_list::validation::model_list_schema::ModelListSchema;
use crate::entrypoints::api::validation::api_schema::{ApiJsonSchema, ErrorSchema};

fn sorted(schema: &impl Serialize) {
    let expected = serde_json::to_string(&serde_json::to_value(schema).unwrap()).unwrap();
    assert_eq!(ApiJsonSchema::encode(schema).unwrap(), expected);
}

#[test]
fn the_wire_schemas_serialize_in_sorted_key_order_even_inside_arrays() {
    let summary = Summary::new(Finish::Stop, 13, 3, 4, 0.5, 1.0, 1.75);
    sorted(&ModelListSchema::new("model"));
    sorted(&ErrorSchema::new("bad \"message\""));
    sorted(&ChatCompletionUsageSchema::new(&summary));
    sorted(&ChatCompletionResponseSchema::new("model", "id", 3, "Hi", &summary));
    for first in [true, false] {
        let chunk = ChatCompletionChunkSchema::new("model", "id", 3, Some("ä\n"), first, None);
        sorted(&chunk);
        let json = serde_json::to_value(&chunk).unwrap();
        assert!(json.get("usage").is_none());
        assert_eq!(json["choices"][0]["delta"].get("role").is_some(), first);
    }
    let last = ChatCompletionChunkSchema::new("model", "id", 3, None, false, Some(&summary));
    sorted(&last);
    let json = serde_json::to_value(last).unwrap();
    assert_eq!(json["usage"]["timings"]["tokens_per_second"], 4.0);
    assert_eq!(json["choices"][0]["delta"], serde_json::json!({}));
}

#[test]
fn developer_parts_effort_and_the_completion_limit_keep_their_precedence() {
    let body=br#"{"messages":[{"role":"developer","content":[{"text":"a"},{},{"text":"b"}]}],"unknown":1,"reasoning_effort":"off","max_completion_tokens":0,"max_tokens":5}"#;
    let (messages, effort, budget, stream) = ChatCompletionRequestSchema::parse(body).unwrap().translate(Effort::High, 20).unwrap();
    assert_eq!(messages[0].role(), Role::System);
    assert_eq!(messages[0].content(), "ab");
    assert_eq!((effort, budget, stream), (Effort::Off, 1, false));
}

#[test]
fn scheduling_metadata_never_changes_the_messages() {
    for (field, expected) in [(r#""agent-01""#, Some("agent-01")), (r#""""#, None), ("true", None), ("null", None)] {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"same"}}],"user":{field}}}"#);
        let mut request = ChatCompletionRequestSchema::parse(body.as_bytes()).unwrap();
        assert_eq!(request.take_user().as_deref(), expected);
        let (messages, ..) = request.translate(Effort::High, 20).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content(), "same");
    }
}

#[test]
fn function_calls_keep_json_types_and_one_index_per_streamed_call() {
    let source = br#"{"messages":[],"tools":[{"type":"function","function":{"name":"find","parameters":{"type":"object","properties":{"key":{"type":"string"},"page":{"type":"integer"},"list":{"type":"array"},"all":{"type":"boolean"}},"required":["key"]}}}],"tool_choice":"required"}"#;
    let tools = ChatCompletionRequestSchema::parse(source).unwrap().take_tools().unwrap();
    assert!(tools.required());
    let body = "<function=find>\n<parameter=key>\n007\n</parameter>\n<parameter=page>2</parameter><parameter=list>[1,2]</parameter><parameter=all>true</parameter></function>";
    let call = tools.decode_call(body, "id", 0, false).unwrap();
    let summary = Summary::new(Finish::Stop, 12, 0, 7, 0.1, 0.2, 0.8);
    let calls = [call];
    let response = ChatCompletionResponseSchema::new("model", "id", 5, "", &summary).calls(&calls, true);
    sorted(&response);
    let response = serde_json::to_value(response).unwrap();
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert!(choice["message"]["content"].is_null());
    let emitted = &choice["message"]["tool_calls"][0];
    assert!(emitted.get("index").is_none());
    assert_eq!(emitted["function"]["arguments"], r#"{"all":true,"key":"007","list":[1,2],"page":2}"#);
    for position in 0..2 {
        let delta = tools.decode_call(body, "id", position, true).unwrap();
        let chunk = ChatCompletionChunkSchema::new("model", "id", 5, None, position == 0, None).call(&delta);
        sorted(&chunk);
        let chunk = serde_json::to_value(chunk).unwrap();
        let frame = &chunk["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(frame["index"], position);
        assert_eq!(frame["function"], emitted["function"]);
        assert_eq!(frame["id"] == emitted["id"], position == 0);
    }
    let last = ChatCompletionChunkSchema::new("model", "id", 5, None, false, Some(&summary)).finish_calls();
    sorted(&last);
    assert_eq!(serde_json::to_value(last).unwrap()["choices"][0]["finish_reason"], "tool_calls");
}

#[test]
fn result_ids_restore_call_order_even_when_the_client_finishes_in_reverse() {
    let input = r#"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"first","arguments":"{\"q\":\"hi\"}"}},{"id":"b","type":"function","function":{"name":"second","arguments":"{}"}}]},{"role":"tool","tool_call_id":"b","content":"second answer"},{"role":"tool","tool_call_id":"a","content":"first answer"}]}"#;
    for variant in [input.to_owned(), input.replace("\"content\":null,", "")] {
        let (messages, ..) = ChatCompletionRequestSchema::parse(variant.as_bytes()).unwrap().translate(Effort::Off, 1).unwrap();
        assert_eq!(messages[0].calls()[0], "\n<function=first>\n<parameter=q>\nhi\n</parameter>\n</function>\n");
        assert_eq!(messages[1].content(), "first answer");
        assert_eq!(messages[2].content(), "second answer");
    }
    for bad in ["a", "missing"] {
        let broken = input.replace("\"tool_call_id\":\"b\"", &format!("\"tool_call_id\":\"{bad}\""));
        assert!(ChatCompletionRequestSchema::parse(broken.as_bytes()).is_err());
    }
    let invalid = input.replace("\"arguments\":\"{}\"", "\"arguments\":\"[]\"");
    assert!(ChatCompletionRequestSchema::parse(invalid.as_bytes()).unwrap().translate(Effort::Off, 1).is_err());
}

#[test]
fn named_choices_and_serial_calls_reject_unavailable_and_malformed_output() {
    let request = br#"{"messages":[],"tools":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"b","parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}],"parallel_tool_calls":false,"tool_choice":{"type":"function","function":{"name":"b"}}}"#;
    let tools = ChatCompletionRequestSchema::parse(request).unwrap().take_tools().unwrap();
    let valid = "<function=b><parameter=x>0</parameter></function>";
    assert!(tools.single());
    assert!(tools.decode_call(valid, "id", 0, true).is_ok());
    assert!(tools.decode_call(valid, "id", 1, true).is_err());
    for bad in [
        "<function=a></function>",
        "<function=b></function>",
        "<function=b><parameter=x>2.5</parameter></function>",
        "<function=b><parameter=x>3</function>",
        "<function=b><parameter=x>1</parameter><parameter=x>2</parameter></function>",
    ] {
        assert!(tools.decode_call(bad, "id", 0, false).is_err());
    }
}
