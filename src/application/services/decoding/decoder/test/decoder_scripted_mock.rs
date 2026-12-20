use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_types::{CycleTime, DecoderSnapshot, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::test::error_code_fixture::TEST_FAILED;

#[derive(Debug, PartialEq, Eq)]
pub enum Call {
    Cycle(Vec<(usize, u32)>, bool, Heads),
    Draft(Vec<(usize, u32)>),
    Accept(usize, Vec<u32>),
    Commit(Vec<(usize, usize)>),
    Ingest(Vec<(usize, usize, usize)>),
}
#[derive(Default)]
pub struct DecoderScriptedMock {
    pub calls: Vec<Call>,
    pub proposals: Vec<Proposal>,
    pub verdict: Vec<u32>,
}
impl DecoderServiceInterface for DecoderScriptedMock {
    fn cycle(&mut self, rows: &[(usize, u32)], verify: bool, heads: Heads) -> Result<(CycleTime, &[u32]), AppError> {
        self.calls.push(Call::Cycle(rows.to_vec(), verify, heads));
        Ok((CycleTime::default(), &self.verdict))
    }
    fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<(), AppError> {
        self.calls.push(Call::Commit(accepted.to_vec()));
        Ok(())
    }
    fn propose(&mut self, r: &[(usize, u32)]) -> Result<&[Proposal], AppError> {
        self.calls.push(Call::Draft(r.to_vec()));
        Ok(&self.proposals)
    }
    fn ingest(&mut self, entries: &[(usize, usize, usize)]) -> Result<(), AppError> {
        self.calls.push(Call::Ingest(entries.to_vec()));
        Ok(())
    }
    fn reset(&mut self, _: usize) -> Result<(), AppError> {
        Err(AppError::new(TEST_FAILED, "unexpected reset"))
    }
    fn snapshot(&mut self, _: usize, _: bool) -> Result<DecoderSnapshot, AppError> {
        Err(AppError::new(TEST_FAILED, "unexpected snapshot"))
    }
    fn restore(&mut self, _: usize, _: &DecoderSnapshot) -> Result<(), AppError> {
        Err(AppError::new(TEST_FAILED, "unexpected restore"))
    }
    fn history(&self, _: usize) -> &[u32] {
        panic!("unexpected history")
    }
    fn prefetch(&mut self, _: &[u32], _: std::ops::Range<usize>) -> Result<(), AppError> {
        Err(AppError::new(TEST_FAILED, "unexpected prefetch"))
    }
    fn record_accept(&mut self, s: usize, tokens: &[u32]) {
        self.calls.push(Call::Accept(s, tokens.to_vec()));
    }
}
