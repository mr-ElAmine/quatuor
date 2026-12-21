use std::io::Write;
use std::thread;
use std::time::Instant;

use serde_json::{Value, json};

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::client_types::Client;
use crate::http::server_types::Server;
use crate::http::wire_command::WireCommand;

pub struct ToolsCommand;

impl ToolsCommand {
    pub fn run(workspace: &Workspace, binary: &str) -> Checked {
        let folder = workspace.path("build/benchmarks/tools");
        Server::check(workspace, binary, &folder, |client| {
            WireCommand::verify(&folder, true)?;
            Self::exercise(client)?;
            writeln!(std::io::stdout(), "test-tools: named, parallel, streamed, reordered, automatic, disabled, truncated and invalid requests passed")?;
            Ok(())
        })
    }

    fn city(call: &Value) -> Checked<String> {
        CheckError::require(call["type"] == "function" && call["id"].as_str().is_some_and(|id| !id.is_empty()), "invalid call")?;
        let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().or_fail(|| String::from("arguments must be a JSON string"))?)?;
        let city = args["city"].as_str().or_fail(|| format!("city missing from {args}"))?;
        CheckError::require(args == json!({"city":city}), "extra tool argument")?;
        Ok(city.to_string())
    }

    pub(super) fn cities(calls: &Value) -> Checked<Vec<String>> {
        let calls = calls.as_array().or_fail(|| String::from("expected tool_calls"))?;
        CheckError::require(!calls.is_empty(), "expected at least one tool call")?;
        let mut ids = std::collections::BTreeSet::new();
        calls
            .iter()
            .map(|call| {
                CheckError::require(call["function"]["name"] == "get_temperature" && ids.insert(call["id"].as_str()), "unexpected function or duplicate ID")?;
                Self::city(call)
            })
            .collect()
    }

    fn streamed(client: &Client, body: &Value, reply: &Value, cities: &[String]) -> Checked {
        let mut request = body.clone();
        request["stream"] = json!(true);
        let mut id = None;
        let mut times = Vec::new();
        let mut calls = Vec::new();
        let start = Instant::now();
        let mut last = Value::Null;
        client.stream(&request, |chunk| {
            let part = &chunk["choices"][0];
            CheckError::require(chunk["id"].is_string() && id.get_or_insert_with(|| chunk["id"].clone()) == &chunk["id"], "stream id changed")?;
            CheckError::require(!part["delta"]["content"].as_str().is_some_and(|text| text.contains("<tool_call>")), "tool markup leaked")?;
            if let Some(delta) = part["delta"]["tool_calls"].as_array() {
                CheckError::require(
                    part["finish_reason"].is_null() && delta.len() == 1 && delta[0]["index"] == calls.len(),
                    "invalid streamed index or framing",
                )?;
                times.push(start.elapsed().as_secs_f64());
                calls.push(delta[0].clone());
            }
            last = chunk.clone();
            Ok(())
        })?;
        CheckError::require(
            last["choices"][0]["finish_reason"] == "tool_calls"
                && last["usage"]["completion_tokens"] == reply["usage"]["completion_tokens"]
                && Self::cities(&Value::Array(calls))? == cities,
            "streamed result differs from JSON",
        )?;
        writeln!(std::io::stdout(), "test-tools: {cities:?} after {times:?} seconds")?;
        Ok(())
    }

    fn exercise(client: &Client) -> Checked {
        let weather = json!({"type":"function","function":{"name":"get_temperature","description":"Get the current temperature in Celsius for one city. Call once per city.",
            "parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name only"}},"required":["city"],"additionalProperties":false}}});
        let question = |text: &str| json!([{"role":"user","content":text}]);
        let request = json!({"model":"qwen4-35b-a3b","messages":question("Get the current temperatures for Paris and Rome. Call get_temperature twice in parallel, once per city in the same turn. After receiving both results, report each city with its temperature."),"tools":[weather],"reasoning_effort":"none","max_completion_tokens":200});
        let create = |changes: Value| -> Checked<Value> {
            let mut body = request.clone();
            if let (Some(base), Value::Object(extras)) = (body.as_object_mut(), changes) {
                base.extend(extras);
            }
            Ok(client.post(&body)?["choices"][0].clone())
        };
        let single = create(
            json!({"messages":question("Get the current temperature in Paris."),"tool_choice":{"type":"function","function":{"name":"get_temperature"}},"parallel_tool_calls":false}),
        )?;
        CheckError::require(single["finish_reason"] == "tool_calls" && Self::cities(&single["message"]["tool_calls"])? == ["Paris"], "incorrect named call")?;
        let mut parallel = request.clone();
        parallel["tool_choice"] = json!("required");
        parallel["parallel_tool_calls"] = json!(true);
        let reply = client.post(&parallel)?;
        let choice = &reply["choices"][0];
        let calls = &choice["message"]["tool_calls"];
        let cities = Self::cities(calls)?;
        CheckError::require(
            choice["finish_reason"] == "tool_calls"
                && reply["usage"]["completion_tokens"].as_u64().unwrap_or_default() > 0
                && cities.len() == 2
                && cities.iter().any(|c| c == "Paris")
                && cities.iter().any(|c| c == "Rome")
                && calls[0].get("index").is_none()
                && calls[1].get("index").is_none(),
            "incorrect parallel calls",
        )?;
        Self::streamed(client, &parallel, &reply, &cities)?;
        let result = |i: usize| {
            let celsius = if cities[i] == "Paris" { 13 } else { 27 };
            json!({"role":"tool","tool_call_id":calls[i]["id"],"content":format!("{{\"celsius\": {celsius}}}")})
        };
        let (first, second) = thread::scope(|scope| {
            let worker = scope.spawn(|| result(0));
            let other = result(1);
            worker.join().map(|one| (one, other))
        })
        .map_err(|_| CheckError::new(String::from("tool thread failed")))?;
        let history = |a: &Value, b: &Value| json!([request["messages"][0], choice["message"], a, b]);
        let reversed = history(&second, &first);
        let answer = create(json!({"messages":reversed,"tool_choice":"auto"}))?;
        let ordered = create(json!({"messages":history(&first,&second),"tool_choice":"auto"}))?;
        let content = &answer["message"]["content"];
        CheckError::require(
            answer["finish_reason"] == "stop"
                && *content == ordered["message"]["content"]
                && content.as_str().is_some_and(|text| ["13", "27", "Paris", "Rome"].iter().all(|word| text.contains(word))),
            "incorrect tool follow-up",
        )?;
        let mut clock = weather.clone();
        clock["function"]["name"] = json!("get_time");
        clock["function"]["description"] = json!("Get the current local time in a city.");
        let mixed =
            create(json!({"tools":[weather,clock],"messages":question("Call get_time for Tokyo and get_temperature for Paris in parallel, in one turn.")}))?;
        let actions = mixed["message"]["tool_calls"].as_array().or_fail(|| String::from("missing automatic calls"))?;
        CheckError::require(mixed["finish_reason"] == "tool_calls" && actions.len() == 2, "expected two automatic calls")?;
        for (name, city) in [("get_time", "Tokyo"), ("get_temperature", "Paris")] {
            let action = actions.iter().find(|call| call["function"]["name"] == name).or_fail(|| format!("missing {name}"))?;
            CheckError::require(Self::city(action)? == city, "incorrect automatic argument")?;
        }
        let serial = create(json!({"parallel_tool_calls":false,"tool_choice":"required"}))?;
        CheckError::require(Self::cities(&serial["message"]["tool_calls"])?.len() == 1, "parallel calls not disabled")?;
        let disabled = create(json!({"tool_choice":"none"}))?;
        CheckError::require(disabled["message"]["tool_calls"].is_null() && disabled["finish_reason"] != "tool_calls", "disabled tools returned a call")?;
        let short = create(json!({"max_completion_tokens":3,"tool_choice":"required"}))?;
        CheckError::require(short["finish_reason"] == "length" && short["message"]["tool_calls"].is_null(), "truncated call returned")?;
        for (key, bad) in [
            ("tools", json!([weather, weather])),
            ("messages", json!([reversed[0], reversed[1], reversed[2]])),
            ("tool_choice", json!({"type":"function","function":{"name":"unknown"}})),
        ] {
            let mut body = request.clone();
            body[key] = bad;
            client.invalid(&body)?;
        }
        Ok(())
    }
}
