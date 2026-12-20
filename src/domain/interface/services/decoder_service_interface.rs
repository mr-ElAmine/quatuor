use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_types::{CycleTime, DecoderSnapshot, Heads};
use crate::domain::decoding::draft_types::Proposal;

/// The decoder is statically dispatched, with outputs borrowed up to the next call.
pub trait DecoderServiceInterface {
    fn cycle(&mut self, rows: &[(usize, u32)], verify: bool, heads: Heads) -> Result<(CycleTime, &[u32]), AppError>;
    fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<(), AppError>;
    fn propose(&mut self, requests: &[(usize, u32)]) -> Result<&[Proposal], AppError>;
    fn ingest(&mut self, entries: &[(usize, usize, usize)]) -> Result<(), AppError>;
    fn reset(&mut self, slot: usize) -> Result<(), AppError>;
    fn snapshot(&mut self, slot: usize, kv: bool) -> Result<DecoderSnapshot, AppError>;
    fn restore(&mut self, slot: usize, state: &DecoderSnapshot) -> Result<(), AppError>;
    fn history(&self, slot: usize) -> &[u32];
    fn prefetch(&mut self, tokens: &[u32], positions: std::ops::Range<usize>) -> Result<(), AppError>;
    fn record_accept(&mut self, slot: usize, tokens: &[u32]);
}
