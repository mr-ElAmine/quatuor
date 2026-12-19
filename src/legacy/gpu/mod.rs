//! What is left of V1's GPU facade: the Metal adapter for the callers, and the kernel names V1's code dispatches by.
//! The GPU itself is `GpuService` (src/application/services/infrastructure/gpu/gpu_service.rs).

use std::collections::HashMap;

use anyhow::{Context, Result};

use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::legacy_shim::LegacyShim;

/// The system's Metal GPU: the callers build it, then give it to the engine or to a lab experiment.
pub fn metal() -> Result<Objc2MetalInfrastructure> {
    Objc2MetalInfrastructure::new().map_err(LegacyShim::into_anyhow)
}

/// Each kernel by its Metal name, built once: V1's callers name the kernels by strings.
pub struct KernelNames {
    kernels: HashMap<String, Kernel>,
    lab_kernels: HashMap<String, LabKernel>,
}

impl Default for KernelNames {
    fn default() -> Self {
        Self {
            kernels: (0..Kernel::COUNT).filter_map(Kernel::from_index).map(|kernel| (kernel.to_string(), kernel)).collect(),
            lab_kernels: (0..LabKernel::COUNT).filter_map(LabKernel::from_index).map(|kernel| (kernel.to_string(), kernel)).collect(),
        }
    }
}

impl KernelNames {
    /// The production kernel `name`.
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        self.kernels.get(name).copied().with_context(|| format!("no kernel named {name}"))
    }

    /// The lab kernel `name`.
    pub fn lab_kernel(&self, name: &str) -> Result<LabKernel> {
        self.lab_kernels.get(name).copied().with_context(|| format!("no kernel named {name}"))
    }
}
