//! The recording of `--record`, a temporary bridge: once started, every GPU event of the
//! process becomes one line of canonical JSON in its file (keys sorted, no spaces, no times).
//! The format is that of `.cache/recordings/v1/FORMAT.md`. Part B2 of S5 deletes this file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};

use crate::domain::gpu::gpu_types::Launch;
use crate::domain::kernel::kernel_types::Kernel;

/// Set once the recording starts: while it is off, a hook costs one load and takes no lock.
static RECORDING: AtomicBool = AtomicBool::new(false);

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

pub struct Recorder {
    out: BufWriter<File>,
    /// The first failure; the next wait reports it.
    failure: Option<String>,
    /// The number of the next command buffer.
    next: u64,
    /// The canonical id of each bound buffer and its length, by the buffer's identity (`buffer_identity`).
    ids: HashMap<u64, (usize, usize)>,
}

/// Records every GPU event of this process into `path`, one JSON line each.
pub fn start(path: &Path) -> Result<()> {
    let out = BufWriter::new(File::create(path).with_context(|| format!("cannot create {}", path.display()))?);
    let recorder = Recorder { out, failure: None, next: 0, ids: HashMap::new() };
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

    /// Numbers a new command buffer of `queue` and writes its `begin` line; a split keeps the number.
    pub fn begin(&mut self, queue: &str) -> u64 {
        let cb = self.next;
        self.next += 1;
        self.line(&json!({"event": "begin", "cb": cb, "queue": queue}), true);
        cb
    }

    pub fn event(&mut self, event: &str, cb: u64) {
        self.line(&json!({"event": event, "cb": cb}), true);
    }

    /// Writes the `wait` line, then reports the first failure of the recording.
    pub fn wait(&mut self, cb: u64) -> Result<()> {
        self.event("wait", cb);
        self.failure.as_ref().map_or(Ok(()), |message| Err(anyhow!("the recording failed: {message}")))
    }

    /// The canonical id of the buffer `identity` of `bytes` bytes: the count of distinct buffers bound
    /// before its first binding, so it follows the dispatches and not the order of allocation. Every
    /// buffer V1 binds lives until the command ends: an identity names one buffer for the whole recording.
    fn id(&mut self, identity: u64, bytes: usize) -> usize {
        let next = self.ids.len();
        let (id, known) = *self.ids.entry(identity).or_insert((next, bytes));
        if known != bytes {
            self.fail(String::from("a recorded buffer address names a buffer of another length"));
        }
        id
    }

    /// `binds` gives each bound buffer's length, offset and identity, in binding order.
    pub fn dispatch(&mut self, kernel: Option<Kernel>, binds: impl Iterator<Item = (usize, usize, u64)>, params: &[u8], barrier: bool, launch: Launch) {
        let kernel = kernel.map(|kernel| kernel.to_string()).unwrap_or_default();
        let buffers: Vec<[usize; 4]> = binds.enumerate().map(|(index, (bytes, offset, identity))| [index, bytes, offset, self.id(identity, bytes)]).collect();
        let memory = if launch.shared() > 0 { launch.shared().next_multiple_of(16) } else { 0 };
        let event = json!({
            "barrier": barrier,
            "buffers": buffers,
            "bytes": hex(params),
            "event": "dispatch",
            "groups": launch.groups(),
            "kernel": kernel,
            "threadgroup_memory": memory,
            "threads": launch.threads(),
        });
        self.line(&event, false);
    }
}
