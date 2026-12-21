use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::entrypoints::api::api_error_code::API_INVALID;
use crate::entrypoints::api::validation::api_schema::ApiJsonSchema;

/// Function calls use a JSON string for arguments, even in a streaming delta.
#[derive(Serialize, Deserialize)]
pub struct ToolCallSchema {
    function: Function,
    id: String,
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    index: Option<usize>,
    r#type: String,
}

#[derive(Serialize, Deserialize)]
struct Function {
    arguments: String,
    name: String,
}

impl ToolCallSchema {
    pub fn id(&self) -> &str {
        &self.id
    }

    fn valid_name(name: &str) -> bool {
        (1..=64).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    }

    pub fn history(&self) -> Result<String, AppError> {
        let name = &self.function.name;
        if self.r#type != "function" || !Self::valid_name(name) || self.id.is_empty() {
            return Err(AppError::new(API_INVALID, "invalid assistant tool call"));
        }
        let args: Map<String, Value> =
            serde_json::from_str(&self.function.arguments).or_fail(API_INVALID, || String::from("expected a JSON object in function.arguments"))?;
        let mut params = Vec::with_capacity(args.len());
        for (key, value) in args {
            Self::check_key(&key)?;
            let text = if let Value::String(raw) = value { raw } else { ApiJsonSchema::encode(&value)? };
            params.push((key, text));
        }
        Ok(ChatTemplateService::render_call(name, &params))
    }

    fn check_key(key: &str) -> Result<(), AppError> {
        if key.is_empty() || key.contains(['<', '>', '\n', '\r']) {
            return Err(AppError::new(API_INVALID, "invalid parameter name"));
        }
        Ok(())
    }

    fn argument(text: &str, schema: &Value) -> Result<Value, AppError> {
        let kind = schema.get("type").and_then(Value::as_str);
        if kind == Some("string") {
            return Ok(Value::String(text.to_owned()));
        }
        let value = match serde_json::from_str::<Value>(text) {
            Ok(value) => value,
            Err(_) if kind.is_none() => Value::String(text.to_owned()),
            Err(error) => return Err(error).or_fail(API_INVALID, || String::from("invalid JSON parameter")),
        };
        let valid = match kind {
            Some("integer") => value.is_i64() || value.is_u64(),
            Some("number") => value.is_number(),
            Some("boolean") => value.is_boolean(),
            Some("array") => value.is_array(),
            Some("object") => value.is_object(),
            Some("null") => value.is_null(),
            _ => true,
        };
        if !valid {
            return Err(AppError::new(API_INVALID, "wrong parameter type"));
        }
        Ok(value)
    }

    fn arguments(mut body: &str, parameters: &Value) -> Result<String, AppError> {
        let mut args = Map::new();
        let properties = &parameters["properties"];
        while !body.trim().is_empty() {
            let (key, raw, tail) = ChatTemplateService::parameter(body).or_fail(API_INVALID, || String::from("invalid tool parameter"))?;
            Self::check_key(key)?;
            if args.contains_key(key) || (parameters["additionalProperties"] == false && properties.get(key).is_none()) {
                return Err(AppError::new(API_INVALID, "duplicate or unexpected tool parameter"));
            }
            let spec = &properties[key];
            let value = Self::argument(raw, spec)?;
            if spec["enum"].as_array().is_some_and(|choices| !choices.contains(&value)) {
                return Err(AppError::new(API_INVALID, "tool parameter outside enum"));
            }
            args.insert(key.to_owned(), value);
            body = tail;
        }
        if let Some(keys) = parameters["required"].as_array()
            && keys.iter().any(|key| key.as_str().is_none_or(|k| !args.contains_key(k)))
        {
            return Err(AppError::new(API_INVALID, "missing required tool parameter"));
        }
        ApiJsonSchema::encode(&args)
    }
}

pub struct Tools {
    catalog: BTreeMap<String, Value>,
    required: bool,
    single: bool,
    enabled: bool,
}

impl Tools {
    pub fn new(tools: Vec<Value>, choice: Option<&Value>, parallel: bool) -> Result<Self, AppError> {
        let mut catalog = BTreeMap::new();
        if tools.len() > 128 {
            return Err(AppError::new(API_INVALID, "too many tools"));
        }
        let enabled = !tools.is_empty();
        for tool in tools {
            let function = &tool["function"];
            let name = function["name"].as_str().filter(|n| ToolCallSchema::valid_name(n)).or_fail(API_INVALID, || String::from("invalid tool name"))?;
            if tool["type"] != "function" || function.get("strict").is_some_and(|v| !v.is_null() && v != false) {
                return Err(AppError::new(API_INVALID, "only non-strict function tools are supported"));
            }
            if let Some(params) = function.get("parameters") {
                Self::validate_parameters(params)?;
            }
            if catalog.insert(name.to_owned(), tool).is_some() {
                return Err(AppError::new(API_INVALID, "duplicate tool name"));
            }
        }
        let required = match choice {
            None => false,
            Some(v) if v == "auto" => false,
            Some(v) if v == "none" => {
                catalog.clear();
                false
            }
            Some(v) if v == "required" && enabled => true,
            Some(v) if v["type"] == "function" => {
                let name = v["function"]["name"].as_str().or_fail(API_INVALID, || String::from("missing tool_choice name"))?;
                catalog.retain(|key, _| key == name);
                if catalog.is_empty() {
                    return Err(AppError::new(API_INVALID, "unknown tool_choice function"));
                }
                true
            }
            Some(_) => return Err(AppError::new(API_INVALID, "invalid tool_choice")),
        };
        Ok(Self { catalog, required, single: !parallel, enabled })
    }

    fn validate_parameters(params: &Value) -> Result<(), AppError> {
        if !params.is_object()
            || params.get("type").is_some_and(|v| v != "object")
            || params.get("properties").is_some_and(|v| !v.is_object())
            || params.get("required").is_some_and(|v| v.as_array().is_none_or(|a| a.iter().any(|key| !key.is_string())))
        {
            return Err(AppError::new(API_INVALID, "expected object parameters"));
        }
        if let Some(properties) = params["properties"].as_object() {
            for key in properties.keys() {
                ToolCallSchema::check_key(key)?;
            }
        }
        Ok(())
    }

    pub fn signatures(&self) -> Result<String, AppError> {
        Ok(self.catalog.values().map(ApiJsonSchema::encode).collect::<Result<Vec<_>, _>>()?.join("\n"))
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn required(&self) -> bool {
        self.required
    }

    pub fn single(&self) -> bool {
        self.single
    }

    pub fn decode_call(&self, body: &str, id: &str, position: usize, stream: bool) -> Result<ToolCallSchema, AppError> {
        let (name, args) = ChatTemplateService::function(body).or_fail(API_INVALID, || String::from("malformed tool call"))?;
        let tool = self.catalog.get(name).or_fail(API_INVALID, || String::from("unavailable tool"))?;
        if self.single && position != 0 {
            return Err(AppError::new(API_INVALID, "parallel calls disabled"));
        }
        let arguments = ToolCallSchema::arguments(args, &tool["function"]["parameters"])?;
        Ok(ToolCallSchema {
            function: Function { arguments, name: name.to_owned() },
            id: format!("call_{id}_{position}"),
            index: stream.then_some(position),
            r#type: String::from("function"),
        })
    }
}
