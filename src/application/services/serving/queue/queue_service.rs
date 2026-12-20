use std::sync::mpsc::{self, Receiver, Sender};

use crate::application::services::serving::queue::queue_error_code::{QUEUE_CLOSED, QUEUE_DROPPED};
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::clock::clock_types::Instant;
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

    pub fn submit(&self, prompt: Vec<u32>, head: usize, max_tokens: usize, received: Instant) -> Result<EventStream, AppError> {
        let (job, stream) = Job::new(prompt, head, max_tokens, received);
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
        (Self { prompt, head, max_tokens, received, sink: EventSink { events } }, EventStream { events: receiver })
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
