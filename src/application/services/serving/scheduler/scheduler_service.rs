//! The GPU thread: it admits requests into the engine's slots, reads their prompts and runs
//! speculative cycles over every stream at once.
//!
//! Each loop turn reads one cycle of prompt rows (up to `MAX_ROWS`, shared by the streams
//! still reading), then runs one speculative cycle for the streams already writing: a long
//! prompt delays the other streams by one cycle per turn, not by its whole length.
//!
//! A prompt is read from the longest prefix whose state the scheduler still has:
//! - the history of a free slot (the stream that ended there, when the prompt extends it);
//! - the mark of a free slot: its state at the end of the last prompt it read, without the
//!   answer (the next turn of the same conversation renders the answer again, and its tokens
//!   may differ from those generated);
//! - a head: the state and KV rows at the end of the system messages, shared by agents with
//!   the same system prompt, copied into any slot. The first stream that reads a head stops
//!   its cycle there for the snapshot; the streams with the same head wait for it.

use crate::application::services::serving::queue::queue_service::{Job, JobInbox};
use crate::application::services::serving::scheduler::scheduler_admission_service::{SchedulerAdmissionService, Start};
use crate::application::services::serving::scheduler::scheduler_error_code::{SCHEDULER_STATE, SCHEDULER_WARMUP};
use crate::application::services::serving::scheduler::scheduler_reading_service::SchedulerReadingService;
use crate::application::services::serving::scheduler::scheduler_writing_service::SchedulerWritingService;
use crate::application::services::text::chat_template::chat_template_service::ChatTemplateService;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{DecoderSnapshot, Heads, Requests, Tokens};
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::serving::serving_types::{Event, Finish, Summary};

/// Head snapshots kept, the least recently used dropped first.
const HEADS: usize = 4;

/// Poll until every slot is spoken for, 48 ms of silence, or 192 ms of arrivals.
const QUIET_POLLS: usize = 12;
const WAVE_POLLS: usize = QUIET_POLLS * 4;

enum Phase {
    /// The prompt's first `read` tokens are in the slot.
    Reading { read: usize },
    /// The slot generates; `next` is the last kept token, the input of the next cycle.
    Writing { next: u32 },
}

struct Stream {
    job: Job,
    phase: Phase,
    reused: usize,
    produced: usize,
    /// Bytes of text not yet sent: an unfinished UTF-8 sequence.
    pending: Vec<u8>,
    admitted: f64,
    first_token: f64,
}

/// The state of a stream at the end of a history, target and draft.
struct Saved {
    engine: DecoderSnapshot,
    /// The loop turn of its last use.
    used: u64,
}

pub struct SchedulerService<'s, D: DecoderServiceInterface> {
    engine: &'s mut D,
    clock: &'s dyn ClockServiceInterface,
    tokenizer: &'s dyn TokenizerServiceInterface,
    /// The draft threshold, or `None` for `default_threshold` of each cycle's streams.
    threshold: Option<f32>,
    context: usize,
    stops: Vec<u32>,
    slots: Vec<Option<Stream>>,
    /// State at the end of each prompt. The draft backs up rows its ring may overwrite.
    marks: Vec<Option<DecoderSnapshot>>,
    heads: Vec<Saved>,
    /// The loop turn when each slot last ended a stream.
    freed: Vec<u64>,
    turn: u64,
}

impl<'s, D: DecoderServiceInterface> SchedulerService<'s, D> {
    /// `slots` streams at most, each of `context` positions: the engine and the draft must
    /// have been opened with at least as many.
    pub fn new(
        engine: &'s mut D,
        clock: &'s dyn ClockServiceInterface,
        tokenizer: &'s dyn TokenizerServiceInterface,
        slots: usize,
        context: usize,
        threshold: Option<f32>,
    ) -> Result<Self, AppError> {
        let stops = vec![tokenizer.eos(), ChatTemplateService::token(tokenizer, "<|endoftext|>")?, ChatTemplateService::token(tokenizer, "<|im_end|>")?];
        Ok(Self {
            engine,
            clock,
            tokenizer,
            threshold,
            context,
            stops,
            slots: (0..slots).map(|_| None).collect(),
            marks: (0..slots).map(|_| None).collect(),
            heads: Vec::new(),
            freed: vec![0; slots],
            turn: 0,
        })
    }

    /// Runs one short request to its end: the GPU pipelines are built and the weights' pages
    /// touched before the first client waits on them.
    pub fn warm(&mut self, prompt: Vec<u32>) -> Result<(), AppError> {
        let (job, receiver) = Job::new(prompt, 0, 2 * D_BLOCK, self.clock.now());
        self.admit(job)?;
        while self.slots[0].is_some() {
            self.read()?;
            self.write()?;
        }
        match receiver.last() {
            Some(Event::End(_)) => Ok(()),
            Some(Event::Error(message)) => Err(AppError::new(SCHEDULER_WARMUP, format!("warm-up: {message}"))),
            _ => Err(AppError::new(SCHEDULER_WARMUP, "warm-up: the request did not end")),
        }
    }

    /// Serves the jobs until their senders are all gone and every stream has ended.
    pub fn run(mut self, jobs: &JobInbox) -> Result<(), AppError> {
        let mut pending = Vec::with_capacity(self.slots.len());
        loop {
            self.turn += 1;
            let idle = self.slots.iter().all(Option::is_none);
            if idle && pending.is_empty() {
                let Some(first) = jobs.next_blocking() else { return Ok(()) };
                pending.push(first);
                self.collect_wave(jobs, &mut pending);
            }
            while self.slots.iter().any(Option::is_none) {
                let Some(job) = pending.pop().or_else(|| jobs.next_ready()) else { break };
                self.admit(job)?;
                // Preserve the first full prompt cycle of the same requests sent in order.
                if idle && self.slots.iter().flatten().any(|s| matches!(s.phase, Phase::Reading { read } if s.job.prompt().len() - read >= MAX_ROWS)) {
                    break;
                }
            }
            self.read()?;
            self.write()?;
        }
    }

    /// Bound the wait to a new burst. Active writers never wait for clients to join.
    fn collect_wave(&self, jobs: &JobInbox, pending: &mut Vec<Job>) {
        let mut last_arrival = 0;
        for poll in 0..=WAVE_POLLS {
            if poll > 0 {
                self.clock.sleep(0.004);
            }
            while pending.len() < self.slots.len() {
                let Some(job) = jobs.next_ready() else { break };
                pending.push(job);
                last_arrival = poll;
            }
            if pending.len() == self.slots.len() || poll - last_arrival == QUIET_POLLS {
                break;
            }
        }
        // Reverse order for pop(). Equal keys carry exactly the same model input and limit.
        pending.sort_unstable_by(|a, b| b.admission_key().cmp(&a.admission_key()));
    }

    /// Puts `job` in a free slot, from the longest prefix of its prompt whose state is kept.
    fn admit(&mut self, job: Job) -> Result<(), AppError> {
        let fits = !job.prompt().is_empty() && job.prompt().len() + D_BLOCK < self.context;
        if !fits {
            let message = format!("the prompt has {} tokens; a slot holds {} positions", job.prompt().len(), self.context);
            job.send(Event::Error(message));
            return Ok(());
        }
        let mut free = self.slots.iter().enumerate().filter(|(_, slot)| slot.is_none()).map(|(slot, _)| slot);
        let oldest = free.clone().min_by_key(|&s| self.freed[s]).or_fail(SCHEDULER_STATE, || String::from("a free slot"))?;
        let mut admission = SchedulerAdmissionService::new(job.prompt(), oldest);
        for slot in free.by_ref() {
            admission.consider(self.engine.history(slot), slot, Start::Live);
            if let Some(mark) = &self.marks[slot] {
                admission.consider(mark.target().tokens(), slot, Start::Mark);
            }
        }
        for (i, head) in self.heads.iter().enumerate() {
            admission.consider(head.engine.target().tokens(), oldest, Start::Head(i));
        }
        let (reused, slot, start) = admission.selected();
        match start {
            Start::Live => {}
            Start::Mark => {
                let mark = self.marks[slot].as_ref().or_fail(SCHEDULER_STATE, || String::from("the mark"))?;
                self.engine.restore(slot, mark)?;
            }
            Start::Head(i) => {
                self.start_from_head(slot, i)?;
            }
            Start::Fresh => {
                self.engine.reset(slot)?;
            }
        }
        // A busy slot cannot lend its old mark. Release it before reading the next prompt.
        self.marks[slot] = None;
        let admitted = self.clock.seconds_since(job.received());
        self.slots[slot] = Some(Stream { job, phase: Phase::Reading { read: reused }, reused, produced: 0, pending: Vec::new(), admitted, first_token: 0.0 });
        Ok(())
    }

    /// Copies head snapshot `i` into `slot`, overwriting its rows.
    fn start_from_head(&mut self, slot: usize, i: usize) -> Result<(), AppError> {
        let head = &mut self.heads[i];
        self.engine.restore(slot, &head.engine)?;
        head.used = self.turn;
        Ok(())
    }

    /// Before a cycle of prompt rows: a stream that has not passed its head starts from a
    /// head snapshot of the same tokens, if one has been taken since its admission.
    fn take_heads(&mut self) -> Result<(), AppError> {
        for slot in 0..self.slots.len() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = &self.slots[slot] else { continue };
            if job.head() == 0 || *read >= job.head() {
                continue;
            }
            let head = &job.prompt()[..job.head()];
            if let Some(i) = self.heads.iter().position(|h| h.engine.target().tokens() == head) {
                self.start_from_head(slot, i)?;
                let stream = self.slots[slot].as_mut().or_fail(SCHEDULER_STATE, || String::from("a reading stream"))?;
                stream.phase = Phase::Reading { read: stream.job.head() };
                stream.reused = stream.job.head();
            }
        }
        Ok(())
    }

    /// One cycle of prompt rows, shared in slot order by the streams still reading. Of the
    /// streams reading the same head, the one furthest in it reads on and stops at its end;
    /// the others wait for its snapshot.
    fn read(&mut self) -> Result<(), AppError> {
        self.take_heads()?;
        // (head, slot, read) of the stream that reads each head.
        let mut reading = SchedulerReadingService::default();
        for (slot, stream) in self.slots.iter().enumerate() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = stream else { continue };
            if *read >= job.head() {
                continue;
            }
            let head = &job.prompt()[..job.head()];
            reading.nominate(head, slot, *read);
        }
        for (slot, stream) in self.slots.iter().enumerate() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = stream else { continue };
            if !reading.add(slot, job.prompt(), job.head(), *read) {
                break;
            }
        }
        let rows = reading.rows();
        let parts = reading.parts();
        if rows.is_empty() {
            return Ok(());
        }
        // The rows the next read cycle will take, about: the prompts of the reading streams on
        // from this cycle's rows, in slot order, up to a cycle. Their table rows come from the
        // disk while the GPU runs this cycle.
        let mut ahead = MAX_ROWS;
        for (slot, stream) in self.slots.iter().enumerate() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = stream else { continue };
            let from = read + parts.iter().find(|part| part.0 == slot).map_or(0, |part| part.2);
            let to = job.prompt().len().min(from + ahead);
            self.engine.prefetch(job.prompt(), from..to)?;
            ahead -= to - from;
            if ahead == 0 {
                break;
            }
        }
        // One token per reading stream: the one after its last row.
        let (_, tokens) = self.engine.cycle(rows, false, Heads::Last)?;
        let tokens: Tokens = tokens.iter().copied().collect();
        self.engine.ingest(parts)?;
        let admitted = reading.into_parts();
        for (&(slot, _, count), &next) in admitted.iter().zip(&tokens) {
            let stream = self.slots[slot].as_mut().or_fail(SCHEDULER_STATE, || String::from("a reading slot holds a stream"))?;
            let Phase::Reading { read } = &mut stream.phase else { continue };
            *read += count;
            if *read == stream.job.head()
                && *read < stream.job.prompt().len()
                && !self.heads.iter().any(|h| h.engine.target().tokens().len() == *read && stream.job.prompt().starts_with(h.engine.target().tokens()))
            {
                let saved = Saved { engine: self.engine.snapshot(slot, true)?, used: self.turn };
                if self.heads.len() == HEADS {
                    let lru = (0..HEADS).min_by_key(|&i| self.heads[i].used).or_fail(SCHEDULER_STATE, || String::from("a head"))?;
                    self.heads.swap_remove(lru);
                }
                self.heads.push(saved);
            }
            if *read == stream.job.prompt().len() {
                self.engine.record_accept(slot, &[next]);
                stream.phase = Phase::Writing { next };
                stream.first_token = self.clock.seconds_since(stream.job.received());
                self.marks[slot] = Some(self.engine.snapshot(slot, false)?);
                self.keep(slot, &[next]);
            }
        }
        Ok(())
    }

    /// One speculative cycle for the streams writing: the draft proposes a block for each,
    /// the target verifies them all, each keeps its agreed prefix and the target's token.
    fn write(&mut self) -> Result<(), AppError> {
        let requests: Requests = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, stream)| match stream {
                Some(Stream { phase: Phase::Writing { next }, .. }) => Some((slot, *next)),
                _ => None,
            })
            .collect();
        if requests.is_empty() {
            return Ok(());
        }
        let mut writing = SchedulerWritingService::new(self.threshold);
        writing.write(self.engine, &requests)?;
        for (slot, tokens) in writing.fresh() {
            self.keep(slot, tokens);
        }
        Ok(())
    }

    /// Sends the tokens a stream keeps, up to its first stop and its budget, and ends it when
    /// it stops, reaches its budget or fills its slot. A stream whose client left ends too.
    fn keep(&mut self, slot: usize, tokens: &[u32]) {
        let Some(stream) = self.slots[slot].as_mut() else { return };
        let room = stream.job.max_tokens() - stream.produced;
        let closing = stream.job.stop_token();
        let stop = tokens.iter().position(|t| self.stops.contains(t) || closing == Some(*t));
        let take = stop.map_or(tokens.len(), |s| s + 1).min(room);
        stream.produced += take;
        if let Phase::Writing { next } = &mut stream.phase
            && let Some(&last) = tokens[..take].last()
        {
            *next = last;
        }
        let mut gone = !stream.job.write(self.tokenizer, &tokens[..take], &mut stream.pending);
        let finish = if stop.is_some_and(|s| s < take) {
            Some(Finish::Stop)
        } else if stream.produced >= stream.job.max_tokens() || self.engine.history(slot).len() + D_BLOCK + 1 > self.context {
            Some(Finish::Length)
        } else {
            None
        };
        if !gone && finish == Some(Finish::Stop) && stream.job.unfinished() {
            stream.job.send(Event::Error(String::from("unterminated tool call")));
            gone = true;
        }
        if !gone && let Some(finish) = finish {
            let tail = String::from_utf8_lossy(&std::mem::take(&mut stream.pending)).into_owned();
            if !tail.is_empty() {
                stream.job.send(Event::Text(tail));
            }
            let summary = Summary::new(
                finish,
                stream.job.prompt().len(),
                stream.reused,
                stream.produced,
                stream.admitted,
                stream.first_token,
                self.clock.seconds_since(stream.job.received()),
            );
            stream.job.send(Event::End(summary));
            gone = true;
        }
        if gone {
            self.slots[slot] = None;
            self.freed[slot] = self.turn;
        }
    }
}
