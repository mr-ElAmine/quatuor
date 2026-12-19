use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommonCounterSetTimestamp, MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSamplingPoint, MTLCounterSet, MTLDevice, MTLFence, MTLStorageMode,
};

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::infrastructure::gpu::gpu_error_code::{GPU_COMMANDS_FAILED, GPU_TIMER_FAILED};

/// The timestamps of a timed command buffer: two per dispatch, and its label.
///
/// It runs only in profile mode, so it lives apart from the per-dispatch code and may allocate.
pub struct Objc2MetalTimer {
    samples: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    capacity: usize,
    labels: Vec<String>,
    tick: f64,
    /// Orders the timed passes: Metal may otherwise run two passes side by side, and each would then be charged part
    /// of the other's time.
    fence: Retained<ProtocolObject<dyn MTLFence>>,
}

impl Objc2MetalTimer {
    /// Samples for the first `timer.capacity()` dispatches, each in its own compute pass.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, timer: GpuTimer) -> Result<Self, AppError> {
        if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
            return Err(AppError::new(GPU_TIMER_FAILED, "this GPU has no timestamps at pass boundaries"));
        }
        let sets = device.counterSets().or_fail(GPU_TIMER_FAILED, || "this GPU has no counter sets".to_owned())?;
        // SAFETY: a static string of the Metal framework.
        let wanted = unsafe { MTLCommonCounterSetTimestamp };
        let set = (0..sets.count())
            .map(|i| sets.objectAtIndex(i))
            .find(|set| set.name().to_string() == wanted.to_string())
            .or_fail(GPU_TIMER_FAILED, || "this GPU has no timestamp counter set".to_owned())?;
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&set));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: a positive count of samples.
        unsafe { descriptor.setSampleCount(2 * timer.capacity()) };
        let samples = match device.newCounterSampleBufferWithDescriptor_error(&descriptor) {
            Ok(samples) => samples,
            Err(error) => return Err(AppError::new(GPU_TIMER_FAILED, format!("cannot create a sample buffer: {}", error.localizedDescription()))),
        };
        let fence = device.newFence().or_fail(GPU_TIMER_FAILED, || "cannot create a fence".to_owned())?;
        Ok(Self { samples, capacity: timer.capacity(), labels: Vec::new(), tick: timer.tick(), fence })
    }

    /// Closes the current pass and opens one whose start and end are sampled for the next dispatch, named `label`.
    pub fn next_pass(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        encoder: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        label: &str,
    ) -> Result<(), AppError> {
        let index = self.labels.len();
        if index >= self.capacity {
            // The samples are all used: the rest of the dispatches share one untimed pass.
            if index == self.capacity {
                encoder.endEncoding();
                *encoder = buffer.computeCommandEncoder().or_fail(GPU_COMMANDS_FAILED, || "cannot create a compute encoder".to_owned())?;
                self.labels.push(String::new());
            }
            return Ok(());
        }
        let descriptor = MTLComputePassDescriptor::computePassDescriptor();
        // SAFETY: attachment 0 exists in every pass descriptor.
        let attachment = unsafe { descriptor.sampleBufferAttachments().objectAtIndexedSubscript(0) };
        attachment.setSampleBuffer(Some(&self.samples));
        // SAFETY: the sample index is below the buffer's count, `2 * capacity`.
        unsafe { attachment.setStartOfEncoderSampleIndex(2 * index) };
        // SAFETY: as above.
        unsafe { attachment.setEndOfEncoderSampleIndex(2 * index + 1) };
        // Metal encodes one pass at a time: the current one ends before the next begins, and the next one waits for
        // its end on the GPU.
        encoder.updateFence(&self.fence);
        encoder.endEncoding();
        *encoder =
            buffer.computeCommandEncoderWithDescriptor(&descriptor).or_fail(GPU_COMMANDS_FAILED, || "cannot create a timed compute encoder".to_owned())?;
        encoder.waitForFence(&self.fence);
        self.labels.push(label.to_owned());
        Ok(())
    }

    /// The label and duration, in seconds, of each timed dispatch.
    pub fn durations(self) -> Result<Vec<(String, f64)>, AppError> {
        let count = self.labels.len().min(self.capacity);
        if count == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: the range lies within the buffer's samples, all written by the finished command buffer.
        let data =
            unsafe { self.samples.resolveCounterRange(NSRange::new(0, 2 * count)) }.or_fail(GPU_TIMER_FAILED, || "cannot read the timestamps".to_owned())?;
        let bytes = data.to_vec();
        let ticks: &[u64] = match bytemuck::try_cast_slice(&bytes) {
            Ok(ticks) => ticks,
            Err(error) => return Err(AppError::new(GPU_TIMER_FAILED, format!("timestamps: {error}"))),
        };
        if ticks.len() != 2 * count {
            return Err(AppError::new(GPU_TIMER_FAILED, format!("{} timestamps for {count} dispatches", ticks.len())));
        }
        let tick = self.tick;
        let (pairs, _) = ticks.as_chunks::<2>();
        Ok(self.labels.into_iter().zip(pairs).map(|(label, &[start, end])| (label, end.saturating_sub(start) as f64 * tick)).collect())
    }
}
