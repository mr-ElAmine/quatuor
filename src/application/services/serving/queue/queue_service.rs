use std::sync::mpsc::{self, Receiver, Sender};

use crate::application::services::serving::queue::queue_error_code::{QUEUE_CLOSED, QUEUE_DROPPED};
use crate::application::services::text::chat_template::chat_template_service::ToolDecoder;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::clock::clock_types::Instant;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::serving::serving_types::Event;

#[derive(Clone)]
pub struct QueueService {
    jobs: Sender<Job>,
}

pub struct JobInbox {
    jobs: Receiver<Job>,
}

pub struct EventStream {
    events: Receiver<Event>,
}

struct EventSink {
    events: Sender<Event>,
}

pub struct Job {
    tools: Option<ToolDecoder>,
    user: Option<String>,
    prompt: Vec<u32>,
    head: usize,
    max_tokens: usize,
    sink: EventSink,
    received: Instant,
}

impl QueueService {
    pub fn open() -> (Self, JobInbox) {
        let (jobs, receiver) = mpsc::channel();
        (Self { jobs }, JobInbox { jobs: receiver })
    }

    pub fn submit(
        &self,
        prompt: Vec<u32>,
        head: usize,
        max_tokens: usize,
        received: Instant,
        user: Option<String>,
        tools: Option<ToolDecoder>,
    ) -> Result<EventStream, AppError> {
        let (mut job, stream) = Job::new(prompt, head, max_tokens, received);
        job.user = user;
        job.tools = tools;
        if self.jobs.send(job).is_err() {
            return Err(AppError::new(QUEUE_CLOSED, "the GPU thread has stopped"));
        }
        Ok(stream)
    }
}

impl JobInbox {
    pub fn next_blocking(&self) -> Option<Job> {
        self.jobs.recv().ok()
    }

    pub fn next_ready(&self) -> Option<Job> {
        self.jobs.try_recv().ok()
    }
}

impl Job {
    pub fn new(prompt: Vec<u32>, head: usize, max_tokens: usize, received: Instant) -> (Self, EventStream) {
        let (events, receiver) = mpsc::channel();
        (Self { user: None, tools: None, prompt, head, max_tokens, received, sink: EventSink { events } }, EventStream { events: receiver })
    }

    pub fn admission_key(&self) -> (Option<&str>, usize, &[u32], usize, usize) {
        (self.user.as_deref(), self.prompt.len(), &self.prompt, self.head, self.max_tokens)
    }

    pub fn prompt(&self) -> &[u32] {
        &self.prompt
    }

    pub fn head(&self) -> usize {
        self.head
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn received(&self) -> Instant {
        self.received
    }

    pub fn stop_token(&self) -> Option<u32> {
        self.tools.as_ref().and_then(ToolDecoder::stop)
    }

    pub fn unfinished(&self) -> bool {
        self.tools.as_ref().is_some_and(ToolDecoder::unfinished)
    }

    pub fn write(&mut self, tokenizer: &dyn TokenizerServiceInterface, tokens: &[u32], pending: &mut Vec<u8>) -> bool {
        if let Some(decoder) = &mut self.tools {
            for &token in tokens {
                if let Some(event) = decoder.push(tokenizer, token, pending) {
                    let failed = matches!(event, Event::Error(_));
                    if self.sink.events.send(event).is_err() || failed {
                        return false;
                    }
                }
            }
            return true;
        }
        pending.extend(tokenizer.decode(tokens, false));
        let text = Event::utf8_prefix(pending);
        text.is_empty() || self.send(Event::Text(text))
    }

    pub fn send(&self, event: Event) -> bool {
        self.sink.events.send(event).is_ok()
    }
}

impl EventStream {
    pub fn dropped() -> AppError {
        AppError::new(QUEUE_DROPPED, "the GPU thread dropped the request")
    }
}

impl Iterator for EventStream {
    type Item = Event;
    fn next(&mut self) -> Option<Self::Item> {
        self.events.recv().ok()
    }
}
