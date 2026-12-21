use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::time::Duration;

use crate::check::check_error_types::{CheckError, Checked};

/// The loopback client for live checks. Proxies and redirects must not receive the test prompts.
#[derive(Clone)]
pub struct Client {
    agent: ureq::Agent,
    url: String,
}

impl Client {
    pub fn new(url: String) -> Self {
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(600)))
            .http_status_as_error(false)
            .build()
            .into();
        Self { agent, url }
    }

    pub fn chat(port: u16) -> Self {
        Self::new(format!("http://127.0.0.1:{port}/v1/chat/completions"))
    }

    pub fn get(&self) -> Checked<Value> {
        let response = self.agent.get(&self.url).call()?;
        CheckError::require(response.status().is_success(), format!("GET {}: {}", self.url, response.status()))?;
        Ok(serde_json::from_reader(response.into_body().into_reader())?)
    }

    fn send(&self, body: &[u8], status: u16) -> Checked<ureq::Body> {
        let mut response = self.agent.post(&self.url).header("Content-Type", "application/json").header("Connection", "close").send(body)?;
        if response.status().as_u16() != status {
            return Err(CheckError::new(format!(
                "POST {}: expected HTTP {status}, received {}: {}",
                self.url,
                response.status(),
                response.body_mut().read_to_string()?
            )));
        }
        Ok(response.into_body())
    }

    pub fn post(&self, body: &Value) -> Checked<Value> {
        Ok(serde_json::from_reader(self.send(&serde_json::to_vec(body)?, 200)?.into_reader())?)
    }

    pub fn invalid(&self, body: &Value) -> Checked {
        self.send(&serde_json::to_vec(body)?, 400)?;
        Ok(())
    }

    pub fn stream(&self, body: &Value, consume: impl FnMut(&Value) -> Checked) -> Checked {
        self.stream_bytes(&serde_json::to_vec(body)?, consume)
    }

    pub(super) fn stream_bytes(&self, body: &[u8], consume: impl FnMut(&Value) -> Checked) -> Checked {
        let input = BufReader::new(self.send(body, 200)?.into_reader());
        Self::events(input, consume)
    }

    pub(super) fn events(input: impl BufRead, mut consume: impl FnMut(&Value) -> Checked) -> Checked {
        let mut done = false;
        for line in input.lines() {
            let line = line?;
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(data) = line.strip_prefix("data: ") else {
                return Err(CheckError::new(format!("invalid SSE field: {line}")));
            };
            CheckError::require(!done, "event after [DONE]")?;
            if data == "[DONE]" {
                done = true;
                continue;
            }
            let chunk: Value = serde_json::from_str(data)?;
            if let Some(error) = chunk.get("error") {
                return Err(CheckError::new(format!("stream error: {error}")));
            }
            consume(&chunk)?;
        }
        CheckError::require(done, "incomplete SSE stream")
    }
}
