use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target::target_error_code::TARGET_INDEXER_OFF;
use crate::application::services::model::target::target_error_code::TARGET_QSA_LAYER_MISSING;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::MixerWeights;
use crate::application::services::model::target::target_weights_types::TargetVector;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::IDX_BLOCK;
use crate::domain::kernel::kernel_abi_types::IDX_DIM;
use crate::domain::kernel::kernel_abi_types::IDX_HEADS;
use crate::domain::kernel::kernel_abi_types::IDX_TOP;
use crate::domain::kernel::kernel_abi_types::Row;
use crate::domain::lab::lab_types::IndexerCheck;
use crate::domain::quant::quant_types::GgmlType;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// Recomputes on the CPU, from the GPU's own inputs, what the indexer kernels wrote for the last QSA layer of the
    /// last cycle: the rows' queries, the slot's block keys up to `positions`, the rows' scores and their lists of
    /// blocks. Each is compared with the GPU's, as counts of differences. No cycle may be in flight.
    pub(crate) fn check_indexer(&self, gpu: &GpuService<A>, slot: usize, positions: usize, rows: &[usize]) -> Result<IndexerCheck, AppError> {
        if !self.indexer {
            return Err(AppError::new(TARGET_INDEXER_OFF, format!("the indexer runs past {} positions", self.config.attn().indexer_top_k())));
        }
        let (dim, heads, layer) = (IDX_DIM, IDX_HEADS, self.qsa_layers - 1);
        let qsa = |il| match self.weights.layer(il).mixer() {
            MixerWeights::Qsa(qsa) => Some(qsa),
            MixerWeights::Gdn(_) => None,
        };
        let indexer = (0..self.config.layers()).filter_map(qsa).last().or_fail(TARGET_QSA_LAYER_MISSING, || String::from("a QSA layer"))?.indexer();
        let vectors = gpu.read::<f32>(self.weights.vectors(), &self.settled);
        let vector = |found: Result<TargetVector, AppError>| -> Result<&[f32], AppError> {
            let at = found?.offset() / 4;
            Ok(&vectors[at..at + dim])
        };
        let (q_norm, k_norm) = (vector(indexer.q_norm())?, vector(indexer.k_norm())?);
        let rope = gpu.read::<f32>(&self.rope, &self.settled);
        let bf = GgmlType::quantize_bf16;
        let widen = GgmlType::dequantize_bf16;
        // RMS norm, scale and rotation of one head at `pos`, as the kernels do it.
        let prepare = |v: &mut [f32], norm: &[f32], pos: usize| {
            let inv = 1.0 / ((v.iter().map(|x| x * x).sum::<f32>() / dim as f32 + self.config.eps()).sqrt());
            for (x, w) in v.iter_mut().zip(norm) {
                *x = *x * inv * w;
            }
            for i in 0..32 {
                let (c, s) = (rope[(pos * 32 + i) * 2], rope[(pos * 32 + i) * 2 + 1]);
                let (x0, x1) = (v[i], v[i + 32]);
                v[i] = x0 * c - x1 * s;
                v[i + 32] = x1 * c + x0 * s;
            }
        };
        let mut check = IndexerCheck::default();
        let qraw = gpu.read::<f32>(&self.a.index_qraw, &self.settled);
        let gpu_q = gpu.read::<u16>(&self.a.index_q, &self.settled);
        let infos = gpu.read::<Row>(&self.a.rows, &self.settled);
        for &t in rows {
            for h in 0..heads {
                let mut v = qraw[(t * heads + h) * dim..(t * heads + h + 1) * dim].to_vec();
                prepare(&mut v, q_norm, infos[t].pos as usize);
                for (d, &x) in v.iter().enumerate() {
                    check.query(gpu_q[(t * heads + h) * dim + d], bf(x));
                }
            }
        }
        let keys = &gpu.read::<u16>(&self.state.index_keys, &self.settled)[(slot * self.qsa_layers + layer) * self.context * dim..];
        let blocks = &gpu.read::<u16>(&self.state.index_blocks, &self.settled)[(slot * self.qsa_layers + layer) * self.context / IDX_BLOCK * dim..];
        for b in 0..positions / IDX_BLOCK {
            let mut v: Vec<f32> =
                (0..dim).map(|d| (0..IDX_BLOCK).map(|j| widen(keys[(b * IDX_BLOCK + j) * dim + d])).fold(0.0, |s, k| s + k) / IDX_BLOCK as f32).collect();
            prepare(&mut v, k_norm, b * IDX_BLOCK);
            for (d, &x) in v.iter().enumerate() {
                check.block_value(blocks[b * dim + d], bf(x));
            }
        }
        let scores = gpu.read::<f32>(&self.a.index_scores, &self.settled);
        let lists = gpu.read::<u32>(&self.a.index_lists, &self.settled);
        let width = self.context / IDX_BLOCK;
        for &t in rows {
            let complete = (infos[t].pos as usize + 1) / IDX_BLOCK;
            if complete <= IDX_TOP {
                continue;
            }
            check.sparse_row();
            let row_scores = &scores[t * width..t * width + complete];
            for (b, &on_gpu) in row_scores.iter().enumerate() {
                let score: f32 = (0..heads)
                    .map(|h| (0..dim).map(|d| widen(gpu_q[(t * heads + h) * dim + d]) * widen(blocks[b * dim + d])).sum::<f32>().max(0.0))
                    .sum::<f32>()
                    / (dim as f32).sqrt();
                check.score(score, on_gpu);
            }
            // The top blocks of the GPU's own scores, ties to the earlier block, in order.
            let mut order: Vec<usize> = (0..complete).collect();
            order.sort_by(|&a, &b| row_scores[b].total_cmp(&row_scores[a]).then(a.cmp(&b)));
            let mut top: Vec<u32> = order[..IDX_TOP].iter().map(|&b| b as u32).collect();
            top.sort_unstable();
            check.list(top != lists[t * IDX_TOP..(t + 1) * IDX_TOP]);
        }
        // The gated attention output of every 8th row: over the positions of its list and its
        // tail past IDX_TOP complete blocks, else over every position up to its own.
        let at = &self.config.attn();
        let (q_heads, head, kv_width) = (at.heads(), at.head(), at.kv_heads() * at.head());
        let queries = gpu.read::<f32>(&self.a.queries, &self.settled);
        let qg = gpu.read::<f32>(&self.a.qg, &self.settled);
        let attn = gpu.read::<f32>(&self.a.attn, &self.settled);
        let cache = (slot * self.qsa_layers + layer) * self.context * kv_width;
        let widen_half = |h: &u16| GgmlType::dequantize_f16(*h);
        let kc: Vec<f32> = gpu.read::<u16>(&self.state.keys, &self.settled)[cache..cache + positions * kv_width].iter().map(widen_half).collect();
        let vc: Vec<f32> = gpu.read::<u16>(&self.state.values, &self.settled)[cache..cache + positions * kv_width].iter().map(widen_half).collect();
        for &t in rows.iter().step_by(8) {
            let pos = infos[t].pos as usize;
            let complete = (pos + 1) / IDX_BLOCK;
            let positions: Vec<usize> = if complete <= IDX_TOP {
                (0..=pos).collect()
            } else {
                let list = &lists[t * IDX_TOP..(t + 1) * IDX_TOP];
                list.iter().flat_map(|&b| b as usize * IDX_BLOCK..(b as usize + 1) * IDX_BLOCK).chain(complete * IDX_BLOCK..=pos).collect()
            };
            for h in 0..q_heads {
                let q = &queries[(t * q_heads + h) * head..(t * q_heads + h + 1) * head];
                let kv = (h / (q_heads / at.kv_heads())) * head;
                let logits: Vec<f32> =
                    positions.iter().map(|&j| q.iter().zip(&kc[j * kv_width + kv..]).map(|(a, b)| a * b).sum::<f32>() / (head as f32).sqrt()).collect();
                let most = logits.iter().copied().fold(f32::MIN, f32::max);
                let weights: Vec<f32> = logits.iter().map(|l| (l - most).exp()).collect();
                let total: f32 = weights.iter().sum();
                for d in 0..head {
                    let value: f32 = positions.iter().zip(&weights).map(|(&j, w)| w * vc[j * kv_width + kv + d]).sum::<f32>() / total;
                    let gate = qg[t * 2 * q_heads * head + h * 2 * head + head + d];
                    let expected = value / (1.0 + (-gate).exp());
                    check.attention(expected, attn[(t * q_heads + h) * head + d]);
                }
            }
        }
        Ok(check)
    }
}
