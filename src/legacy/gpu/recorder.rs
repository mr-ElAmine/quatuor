//! The recording of `--record`, a temporary bridge: once started, every GPU event of the
//! process becomes one line of canonical JSON in its file (keys sorted, no spaces, no times).
//! The format is that of `.cache/recordings/v1/FORMAT.md`. S5d deletes this file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};

use crate::legacy::gpu::{Bind, Buffer, Launch, Pipeline};

/// Set once the recording starts: while it is off, a hook costs one load and takes no lock.
static RECORDING: AtomicBool = AtomicBool::new(false);

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

pub struct Recorder {
    out: BufWriter<File>,
    /// The first failure; the next wait reports it.
    failure: Option<String>,
    /// The kernel name of each pipeline state, by its address.
    kernels: HashMap<usize, String>,
    /// The ordinal of each command buffer, by the address of its current Metal command buffer.
    buffers: HashMap<usize, u64>,
    next: u64,
    /// The canonical id of each bound Metal buffer and its length, by the buffer's address.
    ids: HashMap<usize, (usize, usize)>,
}

/// Records every GPU event of this process into `path`, one JSON line each.
pub fn start(path: &Path) -> Result<()> {
    let out = BufWriter::new(File::create(path).with_context(|| format!("cannot create {}", path.display()))?);
    let recorder = Recorder { out, failure: None, kernels: HashMap::new(), buffers: HashMap::new(), next: 0, ids: HashMap::new() };
    let mut slot = RECORDER.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(slot.is_none(), "the recording has already started");
    *slot = Some(recorder);
    RECORDING.store(true, Ordering::Release);
    Ok(())
}

/// Runs `action` on the recorder; `None` and nothing run when the recording is off.
pub fn with<R>(action: impl FnOnce(&mut Recorder) -> R) -> Option<R> {
    if !RECORDING.load(Ordering::Acquire) {
        return None;
    }
    RECORDER.lock().unwrap_or_else(PoisonError::into_inner).as_mut().map(action)
}

/// Records the event that `event` builds; it is built only when the recording is on.
pub fn record(event: impl FnOnce() -> Value) {
    with(|recorder| recorder.line(&event(), true));
}

/// The address of a Metal object: it names the object for the whole recording.
pub fn address<T: ?Sized>(object: &T) -> usize {
    std::ptr::from_ref(object).cast::<u8>() as usize
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().flat_map(|byte| [byte >> 4, byte & 15]).map(|digit| char::from_digit(u32::from(digit), 16).unwrap_or_default()).collect()
}

impl Recorder {
    /// Writes `event`: `serde_json` keeps the keys of its objects sorted. Every event but a
    /// dispatch flushes the file, so a killed server loses nothing.
    pub fn line(&mut self, event: &Value, flush: bool) {
        let written = writeln!(self.out, "{event}").and_then(|()| if flush { self.out.flush() } else { Ok(()) });
        if let Err(error) = written {
            self.fail(format!("cannot write the recording: {error}"));
        }
    }

    fn fail(&mut self, message: String) {
        self.failure.get_or_insert(message);
    }

    pub fn kernel(&mut self, pipeline: &Pipeline, name: &str) {
        self.kernels.insert(address(&*pipeline.state), name.to_owned());
    }

    pub fn begin(&mut self, buffer: usize, queue: &str) {
        let cb = self.next;
        self.next += 1;
        self.buffers.insert(buffer, cb);
        self.line(&json!({"event": "begin", "cb": cb, "queue": queue}), true);
    }

    /// The `cb` of the Metal command buffer at `buffer`.
    fn ordinal(&mut self, buffer: usize) -> u64 {
        let found = self.buffers.get(&buffer).copied();
        if found.is_none() {
            self.fail(String::from("an event names a command buffer that never began"));
        }
        found.unwrap_or_default()
    }

    pub fn event(&mut self, event: &str, buffer: usize) {
        let cb = self.ordinal(buffer);
        self.line(&json!({"event": event, "cb": cb}), true);
    }

    /// `send` committed the Metal command buffer `sent`; the command buffer goes on in `next`.
    pub fn send(&mut self, sent: usize, next: usize) {
        self.event("send", sent);
        let cb = self.ordinal(sent);
        self.buffers.insert(next, cb);
    }

    /// Writes the `wait` line, then reports the first failure of the recording.
    pub fn wait(&mut self, buffer: usize) -> Result<()> {
        self.event("wait", buffer);
        self.failure.as_ref().map_or(Ok(()), |message| Err(anyhow!("the recording failed: {message}")))
    }

    /// The canonical id of `buffer`: the count of distinct Metal buffers bound before its first
    /// binding, so it follows the dispatches and not the order of allocation. Every buffer V1
    /// binds lives until the command ends: an address names one buffer for the whole recording.
    fn id(&mut self, buffer: &Buffer) -> usize {
        let next = self.ids.len();
        let (id, bytes) = *self.ids.entry(address(&*buffer.raw)).or_insert((next, buffer.bytes));
        if bytes != buffer.bytes {
            self.fail(String::from("a recorded buffer address names a buffer of another length"));
        }
        id
    }

    pub fn dispatch(&mut self, pipeline: &Pipeline, buffers: &[Bind<'_>], params: &[u8], barrier: bool, launch: Launch) {
        let kernel = self.kernels.get(&address(&*pipeline.state)).cloned().unwrap_or_default();
        let buffers: Vec<[usize; 4]> = buffers.iter().enumerate().map(|(index, bind)| [index, bind.buffer.bytes, bind.offset, self.id(bind.buffer)]).collect();
        let memory = if launch.shared > 0 { launch.shared.next_multiple_of(16) } else { 0 };
        let event = json!({
            "barrier": barrier,
            "buffers": buffers,
            "bytes": hex(params),
            "event": "dispatch",
            "groups": launch.groups,
            "kernel": kernel,
            "threadgroup_memory": memory,
            "threads": launch.threads,
        });
        self.line(&event, false);
    }
}
