use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_types::SlotSnapshot;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::IDX_BLOCK;
use crate::domain::kernel::kernel_abi_types::IDX_DIM;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// Empties `slot` for a new stream; its history keeps the room reserved at load. No cycle may be in flight.
    pub(crate) fn reset(&mut self, gpu: &mut GpuService<A>, slot: usize) -> Result<(), AppError> {
        self.settled = self.settle(gpu)?;
        self.history[slot].clear();
        let g = &self.config.gdn();
        let conv = self.gdn_layers * (g.conv_kernel() - 1) * g.conv_dim();
        gpu.write::<f32>(&mut self.state.conv, &self.settled)[slot * conv..(slot + 1) * conv].fill(0.0);
        let ssm = self.gdn_layers * g.value_heads() * g.head() * g.head();
        gpu.write::<u16>(&mut self.state.ssm, &self.settled)[slot * ssm..(slot + 1) * ssm].fill(0);
        let ple = (self.config.ple().conv_kernel() - 1) * self.config.ple().ngram() * self.config.streams() * self.config.embd();
        gpu.write::<f32>(&mut self.state.ple, &self.settled)[slot * ple..(slot + 1) * ple].fill(0.0);
        Ok(())
    }

    /// The sizes, in values, of a slot's convolution, GDN and PLE states.
    fn state_sizes(&self) -> (usize, usize, usize) {
        let g = &self.config.gdn();
        (
            self.gdn_layers * (g.conv_kernel() - 1) * g.conv_dim(),
            self.gdn_layers * g.value_heads() * g.head() * g.head(),
            (self.config.ple().conv_kernel() - 1) * self.config.ple().ngram() * self.config.streams() * self.config.embd(),
        )
    }

    /// The state at the end of `slot`'s history, and with `kv` the QSA keys and values of its positions: what `restore`
    /// needs to resume the stream there. No cycle may be in flight.
    pub(crate) fn snapshot(&mut self, gpu: &mut GpuService<A>, slot: usize, kv: bool) -> Result<SlotSnapshot, AppError> {
        let settled = self.settle(gpu)?;
        let (conv, ssm, ple) = self.state_sizes();
        let part = |buffer: &A::Buffer, n: usize| gpu.read::<f32>(buffer, &settled)[slot * n..(slot + 1) * n].to_vec();
        let (mut keys, mut values, mut index_keys, mut index_blocks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if kv {
            let row = self.config.attn().kv_heads() * self.config.attn().head();
            let positions = self.history[slot].len();
            let len = positions * row;
            keys.reserve_exact(self.qsa_layers * len);
            values.reserve_exact(self.qsa_layers * len);
            if self.indexer {
                index_keys.reserve_exact(self.qsa_layers * positions * IDX_DIM);
                index_blocks.reserve_exact(self.qsa_layers * (positions / IDX_BLOCK) * IDX_DIM);
            }
            for layer in 0..self.qsa_layers {
                let at = (slot * self.qsa_layers + layer) * self.context * row;
                keys.extend_from_slice(&gpu.read::<u16>(&self.state.keys, &settled)[at..at + len]);
                values.extend_from_slice(&gpu.read::<u16>(&self.state.values, &settled)[at..at + len]);
                if self.indexer {
                    let at = (slot * self.qsa_layers + layer) * self.context * IDX_DIM;
                    index_keys.extend_from_slice(&gpu.read::<u16>(&self.state.index_keys, &settled)[at..at + positions * IDX_DIM]);
                    let at = at / IDX_BLOCK;
                    index_blocks.extend_from_slice(&gpu.read::<u16>(&self.state.index_blocks, &settled)[at..at + positions / IDX_BLOCK * IDX_DIM]);
                }
            }
        }
        Ok(SlotSnapshot::new(
            self.history[slot].clone(),
            part(&self.state.conv, conv),
            gpu.read::<u16>(&self.state.ssm, &settled)[slot * ssm..(slot + 1) * ssm].to_vec(),
            part(&self.state.ple, ple),
            keys,
            values,
            index_keys,
            index_blocks,
        ))
    }

    /// Resumes in `slot` the stream that `snapshot` closes: its state, its history (in the room reserved at load), and
    /// its KV rows if it holds them. Without them, `slot` must be the slot it was taken from, whose rows of the
    /// history's positions no cycle has written since. No cycle may be in flight.
    pub(crate) fn restore(&mut self, gpu: &mut GpuService<A>, slot: usize, snapshot: &SlotSnapshot) -> Result<(), AppError> {
        self.settled = self.settle(gpu)?;
        let (conv, ssm, ple) = self.state_sizes();
        gpu.write::<f32>(&mut self.state.conv, &self.settled)[slot * conv..(slot + 1) * conv].copy_from_slice(snapshot.conv());
        gpu.write::<u16>(&mut self.state.ssm, &self.settled)[slot * ssm..(slot + 1) * ssm].copy_from_slice(snapshot.ssm());
        gpu.write::<f32>(&mut self.state.ple, &self.settled)[slot * ple..(slot + 1) * ple].copy_from_slice(snapshot.ple());
        if !snapshot.keys().is_empty() {
            let row = self.config.attn().kv_heads() * self.config.attn().head();
            let positions = snapshot.tokens().len();
            let len = positions * row;
            for layer in 0..self.qsa_layers {
                let at = (slot * self.qsa_layers + layer) * self.context * row;
                let from = layer * len..(layer + 1) * len;
                gpu.write::<u16>(&mut self.state.keys, &self.settled)[at..at + len].copy_from_slice(&snapshot.keys()[from.clone()]);
                gpu.write::<u16>(&mut self.state.values, &self.settled)[at..at + len].copy_from_slice(&snapshot.values()[from]);
                if self.indexer {
                    let (len, at) = (positions * IDX_DIM, (slot * self.qsa_layers + layer) * self.context * IDX_DIM);
                    gpu.write::<u16>(&mut self.state.index_keys, &self.settled)[at..at + len]
                        .copy_from_slice(&snapshot.index_keys()[layer * len..(layer + 1) * len]);
                    let (len, at) = (positions / IDX_BLOCK * IDX_DIM, at / IDX_BLOCK);
                    gpu.write::<u16>(&mut self.state.index_blocks, &self.settled)[at..at + len]
                        .copy_from_slice(&snapshot.index_blocks()[layer * len..(layer + 1) * len]);
                }
            }
        }
        snapshot.tokens().clone_into(&mut self.history[slot]);
        Ok(())
    }
}
