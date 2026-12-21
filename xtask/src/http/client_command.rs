use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::client_types::Client;
use crate::http::load_command::Launch;
use crate::http::metrics_types::Metrics;
use crate::http::server_types::Server;
use crate::parity::logits_command::LogitsCommand;
use clap::Args;
use serde_json::{Value, json};

const TASKS: [&str; 8] = [
    "Write a Python function that removes duplicate lines from a file while keeping their order.",
    "Write a Rust function that parses a CSV line with quoted fields, then explain it briefly.",
    "Write a TypeScript function that debounces another function, with a short example.",
    "Write a SQL query that returns the ten customers with the highest total order amount.",
    "Write a Bash script that finds the five largest files under a folder.",
    "Write a Go function that reverses a singly linked list, with a test.",
    "Explain the difference between a process and a thread in five sentences.",
    "Write a C function that checks whether a string is a palindrome, ignoring case.",
];

#[derive(Args)]
struct Conversation {
    #[arg(long)]
    agent_ids: bool,
    #[arg(long)]
    rewind: bool,
}

/// Send streamed chat requests to an existing local server.
#[derive(Args)]
pub struct ClientCommand {
    #[arg(long, default_value = "http://127.0.0.1:8088/v1/chat/completions")]
    url: String,
    #[arg(long, default_value_t = 4)]
    concurrency: usize,
    #[arg(long, default_value_t = 0)]
    requests: usize,
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
    #[arg(long,num_args=1..)]
    shared: Vec<PathBuf>,
    #[arg(long, default_value_t = 6000)]
    shared_bytes: usize,
    #[arg(long,num_args=1..)]
    context: Vec<PathBuf>,
    #[arg(long, default_value_t = 5000)]
    context_bytes: usize,
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u8).range(1..=2))]
    turns: u8,
    #[arg(long)]
    sample: bool,
    #[arg(long)]
    response_hashes: bool,
    #[command(flatten)]
    conversation: Conversation,
    #[arg(long,num_args=1..)]
    start_order: Vec<usize>,
    #[arg(long, default_value_t = 0, conflicts_with = "start_together")]
    start_interval_ms: u64,
    #[arg(long)]
    start_together: bool,
    #[arg(long)]
    journal: Option<PathBuf>,
    #[arg(long, default_value = "")]
    label: String,
}

struct Response {
    started: Instant,
    first: Option<f64>,
    elapsed: f64,
    text: String,
    usage: Value,
}

impl ClientCommand {
    pub(super) fn wave(paths: &[PathBuf], count: usize, launch: &Launch, rewind: bool, order: Vec<usize>, journal: PathBuf) -> Self {
        Self {
            url: format!("http://127.0.0.1:{}/v1/chat/completions", Server::PORT),
            concurrency: count,
            requests: count,
            max_tokens: 300,
            shared: paths[..1].to_vec(),
            shared_bytes: 7800,
            context: paths[1..].to_vec(),
            context_bytes: 4900,
            turns: 1,
            sample: false,
            response_hashes: true,
            conversation: Conversation { agent_ids: launch.agent_ids, rewind },
            start_order: order,
            start_interval_ms: if launch.ordered { 40 } else { 0 },
            start_together: launch.together,
            journal: Some(journal),
            label: String::new(),
        }
    }

    fn read(paths: &[PathBuf], limit: usize) -> Checked<Vec<String>> {
        paths
            .iter()
            .map(|path| {
                let input = fs::read(path).or_fail(|| format!("cannot read {}", path.display()))?;
                Ok(String::from_utf8_lossy(&input).replace("\r\n", "\n").replace('\r', "\n").chars().take(limit).collect())
            })
            .collect()
    }

    fn prompt(&self, i: usize, shared: &str, contexts: &[String]) -> Value {
        let task = TASKS[i % TASKS.len()];
        let content = if contexts.is_empty() { task.to_string() } else { format!("{}\n\nAbout the text above: {task}", contexts[i % contexts.len()]) };
        let mut messages = Vec::new();
        if !shared.is_empty() {
            messages.push(json!({"role":"system","content":shared}));
        }
        messages.push(json!({"role":"user","content":content}));
        if self.conversation.rewind {
            messages.push(json!({"role":"assistant","content":"Revision B."}));
            messages.push(json!({"role":"user","content":"Solve my original task in detail, with examples and tests."}));
        }
        let mut body = json!({"messages":messages,"stream":true,"max_tokens":self.max_tokens});
        if self.conversation.agent_ids {
            body["user"] = json!(format!("agent-{i:04}"));
        }
        body
    }

    fn request(client: &Client, body: &[u8]) -> Checked<Response> {
        let mut text = String::new();
        let mut usage = Value::Null;
        let mut first = None;
        let started = Instant::now();
        client.stream_bytes(body, |chunk| {
            if let Some(piece) = chunk["choices"][0]["delta"]["content"].as_str().filter(|s| !s.is_empty()) {
                first.get_or_insert_with(|| started.elapsed().as_secs_f64());
                text.push_str(piece);
            }
            if chunk["usage"].is_object() {
                usage = chunk["usage"].clone();
            }
            Ok(())
        })?;
        CheckError::require(
            !text.is_empty() && usage["completion_tokens"].as_u64().unwrap_or_default() > 0 && usage["prompt_tokens"].is_u64(),
            "missing text or usage",
        )?;
        Ok(Response { started, first, elapsed: started.elapsed().as_secs_f64(), text, usage })
    }

    fn conversation(&self, client: &Client, mut body: Value, gate: Option<&Barrier>) -> Checked<Vec<Response>> {
        let mut responses = Vec::new();
        for turn in 0..self.turns {
            let payload = serde_json::to_vec(&body)?;
            if let Some(barrier) = gate {
                barrier.wait();
            }
            let result = Self::request(client, &payload);
            if result.is_err()
                && turn + 1 < self.turns
                && let Some(barrier) = gate
            {
                // Release the other second-turn clients before propagating a failed first turn.
                barrier.wait();
            }
            let response = result?;
            if turn + 1 < self.turns {
                let messages = body["messages"].as_array_mut().or_fail(|| String::from("missing chat history"))?;
                messages.push(json!({"role":"assistant","content":response.text}));
                messages.push(json!({"role":"user","content":"Now list two edge cases your answer does not handle, in one sentence each."}));
            }
            responses.push(response);
        }
        Ok(responses)
    }

    fn dispatch(&self, count: usize, shared: &str, contexts: &[String]) -> Checked<Vec<Vec<Response>>> {
        let order = if self.start_order.is_empty() {
            (0..count).collect()
        } else {
            let mut sorted = self.start_order.clone();
            sorted.sort_unstable();
            CheckError::require(self.start_interval_ms > 0 && sorted.iter().copied().eq(0..count), "expected a spaced permutation of all clients")?;
            self.start_order.clone()
        };
        let next = AtomicUsize::new(0);
        let gate = self.start_together.then(|| Barrier::new(count));
        let client = Client::new(self.url.clone());
        let start = Instant::now();
        let mut indexed = thread::scope(|scope| -> Checked<Vec<_>> {
            let mut threads = Vec::new();
            for _ in 0..self.concurrency.min(count) {
                threads.push(scope.spawn(|| -> Checked<Vec<_>> {
                    let mut results = Vec::new();
                    loop {
                        let rank = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = order.get(rank) else {
                            break;
                        };
                        if self.start_interval_ms > 0 {
                            thread::sleep(Duration::from_millis(self.start_interval_ms.saturating_mul(rank as u64)).saturating_sub(start.elapsed()));
                        }
                        let body = self.prompt(i, shared, contexts);
                        results.push((i, self.conversation(&client, body, gate.as_ref())?));
                    }
                    Ok(results)
                }));
            }
            let mut all = Vec::new();
            for handle in threads {
                all.extend(handle.join().map_err(|_| CheckError::new(String::from("chat worker failed")))??);
            }
            Ok(all)
        })?;
        indexed.sort_unstable_by_key(|row| row.0);
        CheckError::require(indexed.len() == count, "incomplete load")?;
        Ok(indexed.into_iter().map(|(_, r)| r).collect())
    }

    fn turn(&self, rows: &[&Response]) -> Value {
        let total = |key: &str| rows.iter().filter_map(|r| r.usage[key].as_u64()).sum::<u64>();
        let mut report = json!({
            "prompt_tokens":total("prompt_tokens"),"completion_tokens":total("completion_tokens"),
            "first_text_seconds":Self::quantiles(rows.iter().filter_map(|r|r.first).collect()),
            "total_seconds":Self::quantiles(rows.iter().map(|r|r.elapsed).collect()),
            "writing_tokens_per_second":Self::quantiles(rows.iter().filter_map(|r|r.usage["timings"]["tokens_per_second"].as_f64()).collect())
        });
        if self.start_together {
            let launches = rows.iter().map(|r| r.started);
            if let (Some(a), Some(b)) = (launches.clone().min(), launches.max()) {
                report["launch_span_ms"] = json!((b.duration_since(a).as_secs_f64() * 1e6).round() / 1000.0);
            }
        }
        if self.response_hashes {
            report["prompt_lengths"] = json!(rows.iter().map(|r| &r.usage["prompt_tokens"]).collect::<Vec<_>>());
            report["cached_lengths"] = json!(rows.iter().map(|r| &r.usage["prompt_tokens_details"]["cached_tokens"]).collect::<Vec<_>>());
            report["response_sha256"] = json!(rows.iter().map(|r| LogitsCommand::sha256(r.text.as_bytes())).collect::<Vec<_>>());
        }
        report
    }

    fn quantiles(mut values: Vec<f64>) -> Value {
        if values.is_empty() {
            return json!({});
        }
        values.sort_by(f64::total_cmp);
        let at = |q: f64| (values[((values.len() - 1) as f64 * q).round_ties_even() as usize] * 100.0).round() / 100.0;
        json!({"p50":at(0.5),"p95":at(0.95),"max":at(1.0)})
    }

    pub fn run(&self, workspace: &Workspace) -> Checked<Value> {
        let count = if self.requests == 0 { self.concurrency } else { self.requests };
        CheckError::require(self.concurrency > 0 && (!self.start_together || count <= self.concurrency), "a barrier needs at least one worker per request")?;
        let shared = Self::read(&self.shared, self.shared_bytes)?.join("\n\n");
        let contexts = Self::read(&self.context, self.context_bytes)?;
        let (responses, wall, sample) = Metrics::measure(workspace, self.sample, || self.dispatch(count, &shared, &contexts))?;
        let turns: Vec<_> = (0..usize::from(self.turns)).map(|turn| self.turn(&responses.iter().map(|r| &r[turn]).collect::<Vec<_>>())).collect();
        let sum = |key: &str| turns.iter().filter_map(|row| row[key].as_u64()).sum::<u64>();
        let mut result = json!({"label":self.label,"unix_time":SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).or_fail(||String::from("bad clock"))?.as_secs(),
            "agents":count,"concurrency":self.concurrency,"turns":self.turns,"max_tokens":self.max_tokens,"per_turn":turns,
            "wall_seconds":(wall*100.0).round()/100.0,"prompt_tokens":sum("prompt_tokens"),
            "completion_tokens_per_second":(10.0*sum("completion_tokens") as f64/wall).round()/10.0});
        if self.start_interval_ms > 0 {
            result["start_interval_ms"] = json!(self.start_interval_ms);
        }
        if !self.start_order.is_empty() {
            result["start_order"] = json!(self.start_order);
        }
        if self.conversation.agent_ids {
            result["agent_ids"] = json!(true);
        }
        if self.conversation.rewind {
            result["rewind"] = json!(true);
        }
        if let Some(sample) = sample {
            result["system"] = sample;
        }
        if let Some(path) = &self.journal {
            let mut file = fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{}", json!({"experiment":"load","result":result}))?;
        }
        Ok(result)
    }
}
