use std::mem;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::target::target_error_code::TARGET_ROWS_INVALID;
use crate::application::services::model::target::target_error_code::TARGET_VERIFY_MISSING;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::GDN_THREADS;
use crate::domain::decoding::decoding_constants::SIDE_COMMIT_SLOTS;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// Keeps the first `count` rows of each slot `(slot, count)` of the last cycle, which verified a draft: the
    /// recurrent states move past them and the slot's stream ends after them. A slot of that cycle left out keeps none
    /// of its rows.
    pub(crate) fn commit(&mut self, gpu: &mut GpuService<A>, accepted: &[(usize, usize)]) -> Result<(), AppError> {
        if !mem::replace(&mut self.uncommitted, false) {
            return Err(AppError::new(TARGET_VERIFY_MISSING, "the last cycle verified no draft"));
        }
        self.settled = self.settle(gpu)?;
        self.scratch.groups.clear();
        for &(group, length) in &self.verified {
            let slot = group.slot as usize;
            let count = accepted.iter().find(|&&(s, _)| s == slot).map_or(0, |&(_, c)| c);
            if count > group.count as usize {
                return Err(AppError::new(TARGET_ROWS_INVALID, format!("slot {slot} ran {} rows, not {count}", group.count)));
            }
            self.history[slot].truncate(length + count);
            if count > 0 {
                self.scratch.groups.push(Group { count: count as u32, ..group });
            }
        }
        let groups = &self.scratch.groups;
        if groups.is_empty() {
            return Ok(());
        }
        gpu.write::<Group>(&mut self.a.groups, &self.settled)[..groups.len()].copy_from_slice(groups);
        let (a, c) = (&self.a, &self.config);
        let g = &c.gdn();
        // A profile times each dispatch on the main queue.
        let side = groups.len() >= SIDE_COMMIT_SLOTS && !gpu.profiling();
        let mut cmd = if side { gpu.commands(GpuQueue::Side)? } else { gpu.commands(GpuQueue::Main)? };
        let step = Step { width: VERIFY_ROWS as u32, layers: self.gdn_layers as u32, eps: c.eps(), ..Step::default() };
        let binds = [(&a.qkvz).into(), (&self.state.conv).into(), (&a.groups).into()];
        Self::labelled(
            gpu,
            &mut cmd,
            Kernel::Model(ModelKernel::GdnConvCommit),
            &binds,
            step,
            Launch::new([g.conv_dim() / 256, groups.len(), self.gdn_layers], [256, 1, 1], 0),
        )?;
        let binds = [(&a.co).into(), (&a.ba).into(), self.weights.vectors().into(), (&self.gdn_vectors).into(), (&self.state.ssm).into(), (&a.groups).into()];
        let launch = Launch::new([g.value_heads(), groups.len(), self.gdn_layers], [GDN_THREADS, 1, 1], 0);
        Self::labelled(gpu, &mut cmd, Kernel::Model(ModelKernel::GdnReplay), &binds, step, launch)?;
        let binds = [(&self.state.ple).into(), (&a.ple_stash).into(), (&a.groups).into()];
        let width = c.streams() * c.embd();
        Self::labelled(
            gpu,
            &mut cmd,
            Kernel::Model(ModelKernel::PleCommit),
            &binds,
            Step::default(),
            Launch::new([width / 256, groups.len(), 1], [256, 1, 1], 0),
        )?;
        // The next use of the state waits for the replay: on the side queue, the GPU runs it
        // while the draft ingests the rows and proposes the next blocks. A profile waits.
        if gpu.profiling() {
            self.settled = gpu.finish(cmd)?.0;
        } else {
            self.committing = Some(gpu.commit(cmd));
        }
        Ok(())
    }

    /// Waits for the GPU to finish the last `commit`.
    pub(super) fn settle(&mut self, gpu: &mut GpuService<A>) -> Result<GpuSettled, AppError> {
        gpu.settle(self.committing.take())
    }
}
