use std::sync::Arc;

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::draft::draft_loader_service::DraftLoaderService;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;

/// The target and draft load separately so the command can time them in order.
pub struct ModelLoadingService<'a> {
    weights: &'a WeightsService,
    target: &'a dyn TargetFileServiceInterface,
    clock: Arc<dyn ClockServiceInterface>,
    slots: usize,
    context: usize,
}

impl<'a> ModelLoadingService<'a> {
    pub fn new(
        weights: &'a WeightsService,
        target: &'a dyn TargetFileServiceInterface,
        clock: Arc<dyn ClockServiceInterface>,
        slots: usize,
        context: usize,
    ) -> Self {
        Self { weights, target, clock, slots, context }
    }

    pub fn load<A: GpuInfrastructureInterface>(
        &self,
        mut gpu: GpuService<A>,
        taps: Vec<usize>,
        captures: Vec<usize>,
        mut progress: impl FnMut(&str),
    ) -> Result<DecoderService<'a, A>, AppError> {
        let target = TargetLoaderService::new(self.weights).load(&mut gpu, self.target, self.slots, self.context, taps, captures, &mut progress)?;
        Ok(DecoderService::new(gpu, target, Arc::clone(&self.clock)))
    }

    pub fn draft<A: GpuInfrastructureInterface>(
        &self,
        decoder: &mut DecoderService<'a, A>,
        file: &'a dyn DraftFileServiceInterface,
        vocab: usize,
    ) -> Result<usize, AppError> {
        let (gpu, settled) = decoder.loading();
        let model = DraftLoaderService::new(self.weights, self.target).load(gpu, settled, file, self.slots, self.context, vocab)?;
        Ok(decoder.attach(model))
    }
}
