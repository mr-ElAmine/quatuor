//! The measurement journal: one JSON object per line, appended, never rewritten.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::Serialize;

#[derive(Serialize)]
struct Entry<'a, T: Serialize> {
    unix_time: u64,
    experiment: &'a str,
    result: &'a T,
}

/// Appends the result of `experiment` to the journal file.
pub fn record<T: Serialize>(journal: &Path, experiment: &str, result: &T) -> Result<()> {
    let unix_time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let line = serde_json::to_string(&Entry { unix_time, experiment, result })?;
    if let Some(parent) = journal.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(journal).with_context(|| format!("cannot open {}", journal.display()))?;
    writeln!(file, "{line}")?;
    Ok(())
}
