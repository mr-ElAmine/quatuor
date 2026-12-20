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
