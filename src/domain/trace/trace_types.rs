use std::collections::BTreeMap;

use serde::Serialize;

use crate::domain::gpu::gpu_types::Launch;

// The fields of each event are declared in sorted order: serde writes them in this order, and a recording line has
// its keys sorted (`tests/recordings/v1/trace-samples.jsonl`).

/// `begin`: a command buffer starts on a queue.
#[derive(Serialize)]
pub struct TraceBegin {
    cb: u64,
    event: &'static str,
    queue: &'static str,
}

impl TraceBegin {
    /// `queue` is `main` or `side`.
    pub fn new(cb: u64, queue: &'static str) -> Self {
        Self { cb, event: "begin", queue }
    }
}

/// `send`, `commit` or `wait` of a command buffer.
#[derive(Serialize)]
pub struct TraceCommands {
    cb: u64,
    event: &'static str,
}

impl TraceCommands {
    pub fn send(cb: u64) -> Self {
        Self { cb, event: "send" }
    }

    pub fn commit(cb: u64) -> Self {
        Self { cb, event: "commit" }
    }

    pub fn wait(cb: u64) -> Self {
        Self { cb, event: "wait" }
    }
}

/// `dispatch`: one compute dispatch, in encoding order.
#[derive(Serialize)]
pub struct TraceDispatch<'a> {
    barrier: bool,
    /// `[index, length, offset, id]` per bound buffer.
    buffers: &'a [[usize; 4]],
    /// The parameter bytes in lowercase hexadecimal.
    bytes: &'a str,
    event: &'static str,
    groups: [usize; 3],
    kernel: &'a str,
    threadgroup_memory: usize,
    threads: [usize; 3],
}

impl<'a> TraceDispatch<'a> {
    pub fn new(kernel: &'a str, barrier: bool, buffers: &'a [[usize; 4]], bytes: &'a str, launch: Launch) -> Self {
        // The memory length given to Metal: `shared` rounded up to 16 bytes, or 0 when the call is not made.
        let threadgroup_memory = if launch.shared() > 0 { launch.shared().next_multiple_of(16) } else { 0 };
        Self { barrier, buffers, bytes, event: "dispatch", groups: launch.groups(), kernel, threadgroup_memory, threads: launch.threads() }
    }
}

/// The rows of a cycle that get the head.
#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TraceHeads {
    Every,
    Last,
}

/// The rows of one slot in a cycle: its history length before the cycle, and its row tokens.
#[derive(Serialize)]
pub struct TraceSlot<'a> {
    pos: usize,
    slot: usize,
    tokens: &'a [u32],
}

impl<'a> TraceSlot<'a> {
    pub fn new(slot: usize, pos: usize, tokens: &'a [u32]) -> Self {
        Self { pos, slot, tokens }
    }
}

/// `cycle`: a target cycle starts.
#[derive(Serialize)]
pub struct TraceCycle<'a> {
    event: &'static str,
    heads: TraceHeads,
    slots: &'a [TraceSlot<'a>],
    verify: bool,
}

impl<'a> TraceCycle<'a> {
    pub fn new(heads: TraceHeads, slots: &'a [TraceSlot<'a>], verify: bool) -> Self {
        Self { event: "cycle", heads, slots, verify }
    }
}

/// `cycle_end`: the greedy tokens a cycle returns.
#[derive(Serialize)]
pub struct TraceCycleEnd<'a> {
    event: &'static str,
    tokens: &'a [u32],
}

impl<'a> TraceCycleEnd<'a> {
    pub fn new(tokens: &'a [u32]) -> Self {
        Self { event: "cycle_end", tokens }
    }
}

/// `accept`: the tokens a stream keeps from one cycle.
#[derive(Serialize)]
pub struct TraceAccept<'a> {
    event: &'static str,
    slot: usize,
    tokens: &'a [u32],
}

impl<'a> TraceAccept<'a> {
    pub fn new(slot: usize, tokens: &'a [u32]) -> Self {
        Self { event: "accept", slot, tokens }
    }
}

/// One line of a recording: each variant writes its event alone, as a JSON object.
#[derive(Serialize)]
#[serde(untagged)]
pub enum TraceLine<'a> {
    Begin(TraceBegin),
    Commands(TraceCommands),
    Dispatch(TraceDispatch<'a>),
    Cycle(&'a TraceCycle<'a>),
    CycleEnd(TraceCycleEnd<'a>),
    Accept(TraceAccept<'a>),
}

/// The canonical id of each bound buffer: the count of distinct buffers bound before its first binding, so that it
/// follows the dispatches and not the order of allocation. Every buffer V1 binds lives until the command ends, so a
/// buffer identity names one buffer for the whole recording.
#[derive(Default)]
pub struct BufferIds {
    /// The id and the length of each buffer, by its identity.
    ids: BTreeMap<u64, (usize, usize)>,
}

impl BufferIds {
    /// The id of the buffer `identity` of `length` bytes; `None` when the identity named a buffer of another length.
    pub fn id(&mut self, identity: u64, length: usize) -> Option<usize> {
        let next = self.ids.len();
        let (id, known) = *self.ids.entry(identity).or_insert((next, length));
        (known == length).then_some(id)
    }
}
