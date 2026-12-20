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

use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::Instant;

use anyhow::{Context, Result};

use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{Heads, SlotSnapshot};
use crate::domain::decoding::draft_types::{DraftSnapshot, Proposal};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::legacy::engine::Engine;
use crate::legacy::engine::draft::Draft;

use crate::legacy::text::tokenizer::token;

/// Head snapshots kept, the least recently used dropped first.
const HEADS: usize = 4;

/// A request for the GPU thread: a tokenized prompt, and where its output goes.
pub struct Job {
    pub prompt: Vec<u32>,
    /// The prompt's first tokens that other requests may share (`chat::head`); 0 for none.
    pub head: usize,
    pub max_tokens: usize,
    pub events: Sender<Event>,
    pub received: Instant,
}

/// What a request receives, in order: text pieces, then one end or one error.
pub enum Event {
    Text(String),
    End(Summary),
    Error(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token.
    Stop,
    /// The token budget or the slot's context.
    Length,
}

/// The counts and times of a finished request, in seconds from its reception.
pub struct Summary {
    pub finish: Finish,
    pub prompt_tokens: usize,
    /// The prompt tokens taken from a kept state instead of being read.
    pub reused_tokens: usize,
    pub completion_tokens: usize,
    pub admitted: f64,
    pub first_token: f64,
    pub ended: f64,
}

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
    engine: SlotSnapshot,
    draft: DraftSnapshot,
    /// The loop turn of its last use.
    used: u64,
}

/// Where an admitted stream starts.
enum Start {
    /// The slot's own history.
    Live,
    /// The slot's mark.
    Mark,
    /// A head snapshot.
    Head(usize),
    Fresh,
}

pub struct Scheduler<'s, 'g, 'd, A: GpuInfrastructureInterface> {
    engine: &'s mut Engine<'g, A>,
    draft: &'s mut Draft<'d, A>,
    tokenizer: &'s dyn TokenizerServiceInterface,
    /// The draft threshold, or `None` for `default_threshold` of each cycle's streams.
    threshold: Option<f32>,
    context: usize,
    stops: Vec<u32>,
    slots: Vec<Option<Stream>>,
    /// Each slot's state at the end of the last prompt it read, without its KV rows, which
    /// stay in the slot until another stream takes it.
    marks: Vec<Option<Saved>>,
    heads: Vec<Saved>,
    /// The loop turn when each slot last ended a stream.
    freed: Vec<u64>,
    turn: u64,
}

impl<'s, 'g, 'd, A: GpuInfrastructureInterface> Scheduler<'s, 'g, 'd, A> {
    /// `slots` streams at most, each of `context` positions: the engine and the draft must
    /// have been opened with at least as many.
    pub fn new(
        engine: &'s mut Engine<'g, A>,
        draft: &'s mut Draft<'d, A>,
        tokenizer: &'s dyn TokenizerServiceInterface,
        slots: usize,
        context: usize,
        threshold: Option<f32>,
    ) -> Result<Self> {
        let stops = vec![tokenizer.eos(), token(tokenizer, "<|endoftext|>")?, token(tokenizer, "<|im_end|>")?];
        Ok(Self {
            engine,
            draft,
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
    pub fn warm(&mut self, prompt: Vec<u32>) -> Result<()> {
        let (events, receiver) = std::sync::mpsc::channel();
        self.admit(Job { prompt, head: 0, max_tokens: 2 * D_BLOCK, events, received: Instant::now() })?;
        while self.slots[0].is_some() {
            self.read()?;
            self.write()?;
        }
        match receiver.try_iter().last() {
            Some(Event::End(_)) => Ok(()),
            Some(Event::Error(message)) => Err(anyhow::anyhow!("warm-up: {message}")),
            _ => Err(anyhow::anyhow!("warm-up: the request did not end")),
        }
    }

    /// Serves the jobs until their senders are all gone and every stream has ended.
    pub fn run(mut self, jobs: Receiver<Job>) -> Result<()> {
        loop {
            self.turn += 1;
            while self.slots.iter().any(Option::is_none) {
                let busy = self.slots.iter().any(Option::is_some);
                let job = if busy {
                    match jobs.try_recv() {
                        Ok(job) => job,
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                } else {
                    match jobs.recv() {
                        Ok(job) => job,
                        Err(_) => return Ok(()),
                    }
                };
                self.admit(job)?;
            }
            self.read()?;
            self.write()?;
        }
    }

    /// Puts `job` in a free slot, from the longest prefix of its prompt whose state is kept.
    fn admit(&mut self, job: Job) -> Result<()> {
        let fits = !job.prompt.is_empty() && job.prompt.len() + D_BLOCK < self.context;
        if !fits {
            let message = format!("the prompt has {} tokens; a slot holds {} positions", job.prompt.len(), self.context);
            drop(job.events.send(Event::Error(message)));
            return Ok(());
        }
        let prompt = &job.prompt;
        // A kept state serves a prompt it is a strict prefix of: a stream reads at least one
        // token, whose row gives the next one.
        let serves = |tokens: &[u32]| !tokens.is_empty() && tokens.len() < prompt.len() && prompt.starts_with(tokens);
        let free: Vec<usize> = (0..self.slots.len()).filter(|&s| self.slots[s].is_none()).collect();
        // Fresh streams and copied heads take the free slot that ended a stream the longest
        // ago: its mark is the least likely to serve again.
        let oldest = *free.iter().min_by_key(|&&s| self.freed[s]).expect("a free slot");
        let mut best = (0, oldest, Start::Fresh);
        for &s in &free {
            let live = self.engine.history(s).len();
            if live > best.0 && serves(self.engine.history(s)) {
                best = (live, s, Start::Live);
            }
            if let Some(mark) = &self.marks[s]
                && mark.engine.tokens().len() > best.0
                && serves(mark.engine.tokens())
            {
                best = (mark.engine.tokens().len(), s, Start::Mark);
            }
        }
        for (i, head) in self.heads.iter().enumerate() {
            if head.engine.tokens().len() > best.0 && serves(head.engine.tokens()) {
                best = (head.engine.tokens().len(), oldest, Start::Head(i));
            }
        }
        let (reused, slot, start) = best;
        match start {
            Start::Live => {}
            Start::Mark => {
                let mark = self.marks[slot].as_mut().expect("the mark");
                self.engine.restore(slot, &mark.engine)?;
                self.draft.restore(self.engine, slot, &mark.draft);
                mark.used = self.turn;
            }
            Start::Head(i) => {
                self.start_from_head(slot, i)?;
            }
            Start::Fresh => {
                self.engine.reset(slot)?;
                self.draft.reset(slot);
                self.marks[slot] = None;
            }
        }
        let admitted = job.received.elapsed().as_secs_f64();
        self.slots[slot] = Some(Stream { job, phase: Phase::Reading { read: reused }, reused, produced: 0, pending: Vec::new(), admitted, first_token: 0.0 });
        Ok(())
    }

    /// Copies head snapshot `i` into `slot`, whose own rows and mark it overwrites.
    fn start_from_head(&mut self, slot: usize, i: usize) -> Result<()> {
        let head = &mut self.heads[i];
        self.engine.restore(slot, &head.engine)?;
        self.draft.restore(self.engine, slot, &head.draft);
        head.used = self.turn;
        self.marks[slot] = None;
        Ok(())
    }

    /// Before a cycle of prompt rows: a stream that has not passed its head starts from a
    /// head snapshot of the same tokens, if one has been taken since its admission.
    fn take_heads(&mut self) -> Result<()> {
        for slot in 0..self.slots.len() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = &self.slots[slot] else { continue };
            if job.head == 0 || *read >= job.head {
                continue;
            }
            let head = &job.prompt[..job.head];
            if let Some(i) = self.heads.iter().position(|h| h.engine.tokens() == head) {
                self.start_from_head(slot, i)?;
                let stream = self.slots[slot].as_mut().expect("a reading stream");
                stream.phase = Phase::Reading { read: stream.job.head };
                stream.reused = stream.job.head;
            }
        }
        Ok(())
    }

    /// One cycle of prompt rows, shared in slot order by the streams still reading. Of the
    /// streams reading the same head, the one furthest in it reads on and stops at its end;
    /// the others wait for its snapshot.
    fn read(&mut self) -> Result<()> {
        self.take_heads()?;
        // (head, slot, read) of the stream that reads each head.
        let mut leaders: Vec<(&[u32], usize, usize)> = Vec::new();
        for (slot, stream) in self.slots.iter().enumerate() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = stream else { continue };
            if *read >= job.head {
                continue;
            }
            let head = &job.prompt[..job.head];
            match leaders.iter_mut().find(|l| l.0 == head) {
                Some(leader) if leader.2 < *read => *leader = (head, slot, *read),
                Some(_) => {}
                None => leaders.push((head, slot, *read)),
            }
        }
        let mut rows = Vec::with_capacity(MAX_ROWS);
        let mut parts = Vec::new();
        for (slot, stream) in self.slots.iter().enumerate() {
            let Some(Stream { job, phase: Phase::Reading { read }, .. }) = stream else { continue };
            let mut end = job.prompt.len();
            if *read < job.head {
                if !leaders.iter().any(|l| l.1 == slot) {
                    continue;
                }
                end = job.head;
            }
            let count = (end - read).min(MAX_ROWS - rows.len());
            if count == 0 {
                break;
            }
            parts.push((slot, rows.len(), count));
            rows.extend(job.prompt[*read..read + count].iter().map(|&t| (slot, t)));
        }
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
            let to = job.prompt.len().min(from + ahead);
            self.engine.prefetch(&job.prompt, from..to)?;
            ahead -= to - from;
            if ahead == 0 {
                break;
            }
        }
        // One token per reading stream: the one after its last row.
        let (_, tokens) = self.engine.cycle(&rows, false, Heads::Last)?;
        self.draft.ingest(self.engine, &parts)?;
        for (&(slot, _, count), &next) in parts.iter().zip(&tokens) {
            let stream = self.slots[slot].as_mut().context("a reading slot holds a stream")?;
            let Phase::Reading { read } = &mut stream.phase else { continue };
            *read += count;
            if *read == stream.job.head
                && *read < stream.job.prompt.len()
                && !self.heads.iter().any(|h| h.engine.tokens().len() == *read && stream.job.prompt.starts_with(h.engine.tokens()))
            {
                let saved = Saved { engine: self.engine.snapshot(slot, true)?, draft: self.draft.snapshot(self.engine, slot, true), used: self.turn };
                if self.heads.len() == HEADS {
                    let lru = (0..HEADS).min_by_key(|&i| self.heads[i].used).expect("a head");
                    self.heads.swap_remove(lru);
                }
                self.heads.push(saved);
            }
            if *read == stream.job.prompt.len() {
                self.engine.record_accept(slot, || vec![next]);
                stream.phase = Phase::Writing { next };
                stream.first_token = stream.job.received.elapsed().as_secs_f64();
                self.marks[slot] =
                    Some(Saved { engine: self.engine.snapshot(slot, false)?, draft: self.draft.snapshot(self.engine, slot, false), used: self.turn });
                self.keep(slot, &[next]);
            }
        }
        Ok(())
    }

    /// One speculative cycle for the streams writing: the draft proposes a block for each,
    /// the target verifies them all, each keeps its agreed prefix and the target's token.
    fn write(&mut self) -> Result<()> {
        let requests: Vec<(usize, u32)> = self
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
        let proposals = self.draft.propose(self.engine, &requests)?;
        let threshold = self.threshold.unwrap_or_else(|| Proposal::default_threshold(requests.len()));
        let proposals: Vec<&[u32]> = proposals.iter().map(|p| &p.tokens()[..p.budget(threshold)]).collect();
        let mut rows = Vec::with_capacity(requests.len() * D_BLOCK);
        for (&(slot, next), proposal) in requests.iter().zip(&proposals) {
            rows.push((slot, next));
            rows.extend(proposal.iter().map(|&t| (slot, t)));
        }
        let (_, target) = self.engine.cycle(&rows, true, Heads::Every)?;
        let mut kept = Vec::with_capacity(requests.len());
        let mut ingest = Vec::with_capacity(requests.len());
        let mut fresh = Vec::with_capacity(requests.len());
        let mut first = 0;
        for (&(slot, _), proposal) in requests.iter().zip(&proposals) {
            let verdict = &target[first..first + proposal.len() + 1];
            let accepted = proposal.iter().zip(verdict).take_while(|(d, t)| d == t).count();
            kept.push((slot, accepted + 1));
            ingest.push((slot, first, accepted + 1));
            let mut tokens = proposal[..accepted].to_vec();
            tokens.push(verdict[accepted]);
            self.engine.record_accept(slot, || tokens.clone());
            fresh.push((slot, tokens));
            first += proposal.len() + 1;
        }
        self.engine.commit(&kept)?;
        self.draft.ingest(self.engine, &ingest)?;
        for (slot, tokens) in fresh {
            self.keep(slot, &tokens);
        }
        Ok(())
    }

    /// Sends the tokens a stream keeps, up to its first stop and its budget, and ends it when
    /// it stops, reaches its budget or fills its slot. A stream whose client left ends too.
    fn keep(&mut self, slot: usize, tokens: &[u32]) {
        let Some(stream) = self.slots[slot].as_mut() else { return };
        let room = stream.job.max_tokens - stream.produced;
        let stop = tokens.iter().position(|t| self.stops.contains(t));
        let take = stop.map_or(tokens.len(), |s| s + 1).min(room);
        stream.produced += take;
        stream.pending.extend(self.tokenizer.decode(&tokens[..take], false));
        if let Phase::Writing { next } = &mut stream.phase
            && let Some(&last) = tokens[..take].last()
        {
            *next = last;
        }
        let text = utf8_prefix(&mut stream.pending);
        let mut gone = !text.is_empty() && stream.job.events.send(Event::Text(text)).is_err();
        let finish = if stop.is_some_and(|s| s < take) {
            Some(Finish::Stop)
        } else if stream.produced >= stream.job.max_tokens || self.engine.history(slot).len() + D_BLOCK + 1 > self.context {
            Some(Finish::Length)
        } else {
            None
        };
        if let Some(finish) = finish {
            let tail = String::from_utf8_lossy(&std::mem::take(&mut stream.pending)).into_owned();
            if !tail.is_empty() {
                drop(stream.job.events.send(Event::Text(tail)));
            }
            let summary = Summary {
                finish,
                prompt_tokens: stream.job.prompt.len(),
                reused_tokens: stream.reused,
                completion_tokens: stream.produced,
                admitted: stream.admitted,
                first_token: stream.first_token,
                ended: stream.job.received.elapsed().as_secs_f64(),
            };
            drop(stream.job.events.send(Event::End(summary)));
            gone = true;
        }
        if gone {
            self.slots[slot] = None;
            self.freed[slot] = self.turn;
        }
    }
}

/// Takes the longest prefix of `bytes` that is complete UTF-8 text; an invalid sequence is
/// replaced, an unfinished one stays for the next tokens.
fn utf8_prefix(bytes: &mut Vec<u8>) -> String {
    let end = match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(_) => bytes.len(),
    };
    let rest = bytes.split_off(end);
    let text = String::from_utf8_lossy(bytes).into_owned();
    *bytes = rest;
    text
}

#[cfg(test)]
mod tests {
    use super::utf8_prefix;

    #[test]
    fn keeps_an_unfinished_sequence() {
        let mut bytes = "é".as_bytes()[..1].to_vec();
        bytes.splice(0..0, b"ab".iter().copied());
        assert_eq!(utf8_prefix(&mut bytes), "ab");
        assert_eq!(bytes, vec![0xC3]);
        bytes.push(0xA9);
        assert_eq!(utf8_prefix(&mut bytes), "é");
        assert!(bytes.is_empty());
    }

    #[test]
    fn replaces_an_invalid_sequence() {
        let mut bytes = vec![b'a', 0xFF, b'b'];
        assert_eq!(utf8_prefix(&mut bytes), "a\u{FFFD}b");
        assert!(bytes.is_empty());
    }
}
