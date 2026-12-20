use arrayvec::ArrayVec;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_BLOCKS;
use crate::domain::decoding::decoding_types::{CycleRows, CycleTime, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;

/// Every request keeps the common prefix and one target token, including when its budget is zero.
#[derive(Default)]
pub struct SpeculationService {
    rows: CycleRows,
    proposals: ArrayVec<(Proposal, usize), MAX_BLOCKS>,
    kept: ArrayVec<(usize, usize), MAX_BLOCKS>,
    entries: ArrayVec<(usize, usize, usize), MAX_BLOCKS>,
    fresh: ArrayVec<(usize, ArrayVec<u32, D_BLOCK>), MAX_BLOCKS>,
}

pub struct StepTime {
    draft: f64,
    verify: f64,
    commit: f64,
    cycle: CycleTime,
}

impl StepTime {
    pub fn draft(&self) -> f64 {
        self.draft
    }

    pub fn verify(&self) -> f64 {
        self.verify
    }

    pub fn commit(&self) -> f64 {
        self.commit
    }

    pub fn cycle(&self) -> CycleTime {
        self.cycle
    }
}

impl SpeculationService {
    pub fn fresh(&self) -> impl Iterator<Item = (usize, &[u32])> {
        self.fresh.iter().map(|(slot, tokens)| (*slot, tokens.as_slice()))
    }

    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    pub fn first(&self) -> (&[u32], &[f32]) {
        let (proposal, budget) = &self.proposals[0];
        (&self.fresh[0].1, &proposal.probabilities()[..*budget])
    }

    pub fn step(
        &mut self,
        decoder: &mut impl DecoderServiceInterface,
        requests: &[(usize, u32)],
        threshold: f32,
        clock: Option<&dyn ClockServiceInterface>,
    ) -> Result<StepTime, AppError> {
        let start = || clock.map(ClockServiceInterface::now);
        let elapsed = |at| clock.zip(at).map_or(0.0, |(c, t)| c.seconds_since(t));
        let at = start();
        self.proposals.clear();
        self.proposals.extend(decoder.propose(requests)?.iter().map(|p| (*p, p.budget(threshold))));
        let draft = elapsed(at);
        let at = start();
        self.rows.clear();
        for (&(slot, anchor), (p, budget)) in requests.iter().zip(&self.proposals) {
            self.rows.push((slot, anchor));
            self.rows.extend(p.tokens()[..*budget].iter().map(|&t| (slot, t)));
        }
        let (cycle, target) = decoder.cycle(&self.rows, true, Heads::Every)?;
        let verify = elapsed(at);
        let at = start();
        self.fresh.clear();
        self.kept.clear();
        self.entries.clear();
        let mut first = 0;
        for (&(slot, _), (p, budget)) in requests.iter().zip(&self.proposals) {
            let verdict = &target[first..=first + budget];
            let accepted = p.tokens()[..*budget].iter().zip(verdict).take_while(|(d, t)| d == t).count();
            let mut tokens = ArrayVec::new();
            tokens.extend(verdict[..=accepted].iter().copied());
            self.fresh.push((slot, tokens));
            self.kept.push((slot, accepted + 1));
            self.entries.push((slot, first, accepted + 1));
            first += budget + 1;
        }
        for (slot, tokens) in self.fresh() {
            decoder.record_accept(slot, tokens);
        }
        decoder.commit(&self.kept)?;
        decoder.ingest(&self.entries)?;
        Ok(StepTime { draft, verify, commit: elapsed(at), cycle })
    }
}
