use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

use crate::domain::gpu::gpu_types::GpuDevice;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;

// Apart from the per-dispatch code: `lab device` reads these facts once, and the name is an owned string.
impl Objc2MetalInfrastructure {
    /// The facts of `device` that the reports need.
    pub fn facts(device: &ProtocolObject<dyn MTLDevice>) -> GpuDevice {
        GpuDevice::new(
            device.name().to_string(),
            device.maxBufferLength() as u64,
            device.recommendedMaxWorkingSetSize(),
            device.currentAllocatedSize() as u64,
            device.hasUnifiedMemory(),
        )
    }
}
