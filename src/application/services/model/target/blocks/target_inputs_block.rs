use std::ops::Range;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Group;
use crate::domain::kernel::kernel_abi_types::Row;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// Writes the CPU-side inputs of the cycle's `rows`: the embedding of each row into its streams, the PLE table rows
    /// of each row, and the row and group descriptions. The scattered table rows are first all asked for, so that their
    /// reads from the disk overlap.
    pub(super) fn inputs(&mut self, gpu: &GpuService<A>, rows: &[(usize, u32)]) -> Result<(), AppError> {
        let (e, streams) = (self.config.embd(), self.config.streams());
        let heads = self.config.ple().heads();
        self.scratch.ple_rows.clear();
        self.scratch.ple_rows.resize(self.scratch.infos.len() * heads, 0);
        for (info, table_rows) in self.scratch.infos.iter().zip(self.scratch.ple_rows.chunks_exact_mut(heads)) {
            self.config.ple().rows(&self.history[info.slot as usize], info.pos as usize, table_rows);
        }
        for (&(_, token), table_rows) in rows.iter().zip(self.scratch.ple_rows.chunks_exact(heads)) {
            self.target_file.prefetch(token, self.scratch.ple_cache.missing(table_rows))?;
        }
        let res = gpu.write::<f32>(&mut self.a.res, &self.settled);
        for (t, &(_, token)) in rows.iter().enumerate() {
            self.target_file.embedding_row(token, &mut self.scratch.row)?;
            for s in 0..streams {
                res[(t * streams + s) * e..][..e].copy_from_slice(&self.scratch.row);
            }
        }
        let emb = gpu.write::<f32>(&mut self.a.emb, &self.settled);
        for (t, table_rows) in self.scratch.ple_rows.chunks_exact(heads).enumerate() {
            let dst = &mut emb[t * e..][..heads * self.config.ple().head()];
            self.scratch.ple_cache.read(table_rows, dst, |ids, out| self.target_file.ple_rows(ids, out))?;
        }
        gpu.write::<Row>(&mut self.a.rows, &self.settled)[..self.scratch.infos.len()].copy_from_slice(&self.scratch.infos);
        gpu.write::<Group>(&mut self.a.groups, &self.settled)[..self.scratch.groups.len()].copy_from_slice(&self.scratch.groups);
        Ok(())
    }

    /// Asks the system to start reading the table rows of `tokens[positions]`, which a later cycle of the stream of
    /// `tokens` will read: the 16 PLE rows of a token lie anywhere in a table of 11.5 GB, and come from the disk unless
    /// the system keeps them. Sent while the GPU runs the cycle before, the reads overlap with it.
    pub(crate) fn prefetch(&mut self, tokens: &[u32], positions: Range<usize>) -> Result<(), AppError> {
        for pos in positions {
            self.config.ple().rows(tokens, pos, &mut self.scratch.table_rows);
            self.target_file.prefetch(tokens[pos], self.scratch.ple_cache.missing(&self.scratch.table_rows))?;
        }
        Ok(())
    }
}
