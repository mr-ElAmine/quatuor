//! The measurement journal: one JSON object per line, appended, never rewritten.

use std::path::Path;

use anyhow::Result;
use serde::Serialize;

use crate::legacy::legacy_shim::LegacyShim;

#[derive(Serialize)]
struct Entry<'a, T: Serialize> {
    unix_time: u64,
    experiment: &'a str,
    result: &'a T,
}

/// Appends the result of `experiment` to the journal file, through the clock and files tools.
pub fn record<T: Serialize>(shim: &LegacyShim, journal: &Path, experiment: &str, result: &T) -> Result<()> {
    let unix_time = shim.unix_seconds();
    let line = serde_json::to_string(&Entry { unix_time, experiment, result })?;
    shim.append_line(journal, &line)
}
