use serde_json::{Value, json};
use std::fs;
use std::path::Path;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::client_types::Client;
use crate::parity::record_command::RecordCommand;

pub struct SplashCommand;

impl SplashCommand {
    /// Keep the exact Unicode inputs of the tracked corpus. All outputs come from the external server.
    pub fn run(workspace: &Workspace, port: u16, output: &Path) -> Checked {
        let mut corpus: Value = serde_json::from_str(&workspace.read("tests/fixtures/splash-reference.json")?)?;
        let endpoint = |path: &str| Client::new(format!("http://127.0.0.1:{port}{path}"));
        let models = endpoint("/v1/models").get()?;
        let model = models["data"][0]["id"].as_str().or_fail(|| String::from("no Splash model"))?;
        for key in ["tokenize", "templates", "greedy"] {
            let rows = corpus[key].as_array_mut().or_fail(|| format!("missing {key} inputs"))?;
            CheckError::require(!rows.is_empty(), format!("empty {key}"))?;
            for row in rows {
                match key {
                    "tokenize" => {
                        let reply = endpoint("/tokenize").post(&json!({"content":row["text"],"add_special":false}))?;
                        CheckError::require(reply["tokens"].is_array(), "missing token IDs")?;
                        row["tokens"] = reply["tokens"].clone();
                    }
                    "templates" => {
                        row["rendered"] = endpoint("/apply-template")
                            .post(&json!({"messages":row["messages"],"reasoning_effort":row["reasoning_effort"],"add_generation_prompt":true}))?;
                    }
                    _ => {
                        let reply =
                            endpoint("/v1/completions").post(&json!({"model":model,"prompt":row["prompt"],"max_tokens":40,"temperature":0,"stream":false}))?;
                        CheckError::require(reply["choices"][0]["text"].is_string(), "missing completion")?;
                        row["text"] = reply["choices"][0]["text"].clone();
                        row["usage"] = reply["usage"].clone();
                    }
                }
            }
        }
        fs::write(output, RecordCommand::encode(&corpus)?)?;
        Ok(())
    }
}
