use crate::application::services::decoding::speculation::speculation_service::SpeculationService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;

pub struct SchedulerWritingService {
    threshold: Option<f32>,
    speculation: SpeculationService,
}

impl SchedulerWritingService {
    pub fn new(threshold: Option<f32>) -> Self {
        Self { threshold, speculation: SpeculationService::default() }
    }

    pub fn write(&mut self, engine: &mut impl DecoderServiceInterface, requests: &[(usize, u32)]) -> Result<(), AppError> {
        let threshold = self.threshold.unwrap_or_else(|| Proposal::default_threshold(requests.len()));
        self.speculation.step(engine, requests, threshold, None)?;
        Ok(())
    }

    pub fn fresh(&self) -> impl Iterator<Item = (usize, &[u32])> {
        self.speculation.fresh()
    }
}
