use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::draft::draft_error_code::DRAFT_ROWS_INVALID;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::{DraftRow, DraftStep};
use crate::domain::kernel::kernel_types::DraftKernel;

impl<A: GpuInfrastructureInterface> DraftModelService<'_, A> {
    /// Adds to the KV cache of each `(slot, first, count)` the rows `first .. first + count`
    /// of the target's last cycle: the next `count` tokens of the slot's stream.
    pub fn ingest(&mut self, gpu: &mut GpuService<A>, target: &TargetModelService<'_, A>, entries: &[(usize, usize, usize)]) -> Result<(), AppError> {
        let total: usize = entries.iter().map(|e| e.2).sum();
        if total > MAX_ROWS {
            return Err(AppError::new(DRAFT_ROWS_INVALID, format!("a draft ingests up to {MAX_ROWS} rows at once")));
        }
        if total == 0 {
            return Ok(());
        }
        let rows = &mut self.scratch.rows;
        rows.clear();
        for &(slot, _, count) in entries {
            Self::check_space(self.filled[slot], count, self.context, slot)?;
            rows.extend((0..count).map(|i| DraftRow { slot: slot as u32, pos: (self.filled[slot] + i) as u32, first: 0, unused: 0 }));
            self.filled[slot] += count;
        }
        gpu.write::<DraftRow>(&mut self.ctx_rows, target.settled(gpu).proof())[..total].copy_from_slice(rows);
        let (e, width) = (self.config.embd(), self.config.targets().len() * self.config.embd());
        let mut cmd = gpu.commands(GpuQueue::Main)?;
        let mut at = 0;
        for &(_, first, count) in entries {
            self.linear(
                gpu,
                target,
                &mut cmd,
                self.weights.fc,
                Bind::new(target.settled(gpu).captures(), first * width * 4),
                Bind::new(&self.ctx, at * e * 4),
                count,
            )?;
            at += count;
        }
        let step = self.step();
        Self::dispatch(
            gpu,
            &mut cmd,
            DraftKernel::DraftNorm,
            &[(&self.ctx).into(), self.weights.vector(self.weights.hidden_norm), (&self.ctx_n).into()],
            step,
            Launch::linear(total, 256),
        )?;
        for l in 0..self.config.layers() {
            let layer = &self.weights.layers[l];
            self.linear(gpu, target, &mut cmd, layer.k, &self.ctx_n, &self.kx, total)?;
            self.linear(gpu, target, &mut cmd, layer.v, &self.ctx_n, &self.vx, total)?;
            let binds = [
                (&self.kx).into(),
                (&self.vx).into(),
                self.weights.vector(layer.k_norm),
                (&self.rope).into(),
                (&self.ctx_rows).into(),
                (&self.keys).into(),
                (&self.values).into(),
            ];
            let step = DraftStep { layer: l as u32, ..step };
            Self::dispatch(gpu, &mut cmd, DraftKernel::KvStore, &binds, step, Launch::new([total, self.config.kv_heads(), 1], [32, 1, 1], 0))?;
        }
        gpu.finish(cmd)?;
        Ok(())
    }
}
