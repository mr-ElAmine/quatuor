use std::collections::BTreeMap;
use std::sync::Arc;

use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::infrastructure::parallel::test::parallel_mock::MockParallelService;
use crate::application::services::model::target::target_buffers_types::PleSet;
use crate::application::services::model::target::target_error_code::TARGET_CONTEXT_INVALID;
use crate::application::services::model::target::target_error_code::TARGET_THREADS_EXCEEDED;
use crate::application::services::model::target::target_error_code::TARGET_WEIGHT_MISSING;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::target::target_weights_types::HcWeights;
use crate::application::services::model::target::target_weights_types::HeadWeights;
use crate::application::services::model::target::target_weights_types::LayerWeights;
use crate::application::services::model::target::target_weights_types::MixerWeights;
use crate::application::services::model::target::target_weights_types::TargetMatrix;
use crate::application::services::model::target::target_weights_types::TargetVector;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::model::weights::weights_types::WeightHandle;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::{ATT_SIMD_GROUPS, MAX_ROWS};
use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::ATT_CHUNKS;
use crate::domain::model::model_types::TensorRef;

#[test]
fn compact_attention_has_room_for_every_launched_chunk() {
    for heads in 1..=16 {
        let bound = TargetLoaderService::attention_parts(heads);
        for rows in 1..=MAX_ROWS {
            let chunks = ATT_CHUNKS.min(ATT_SIMD_GROUPS.div_ceil(heads * rows));
            assert!(rows * chunks <= bound);
        }
    }
}

/// The tensors that V1 loads from the target of the manifest: 595 matrices and 285 vectors.
const LOADED: (usize, usize) = (595, 285);

#[test]
fn cached_ple_rows_keep_their_bits_across_hits_collisions_and_failed_reads() {
    let mut cache = TargetLoaderService::ple_cache(2, 2, 3);
    let mut out = [0.0; 6];
    let mut reads = Vec::new();
    let mut load = |ids: &[usize], dst: &mut [f32]| {
        reads.push(ids[0]);
        dst.copy_from_slice(&[f32::from_bits(ids[0] as u32), -0.0]);
        Ok(())
    };
    cache.read(&[3, 4, 3], &mut out, &mut load).unwrap();
    assert_eq!(out.map(f32::to_bits), [3, 1 << 31, 4, 1 << 31, 3, 1 << 31]);
    assert_eq!(cache.missing(&[3, 4, 5]), [5]);
    let error = || AppError::new(TARGET_WEIGHT_MISSING, "read failed");
    let failure = cache.read(&[5], &mut out[..2], |_, dst| {
        dst.fill(1.0);
        Err(error())
    });
    assert_eq!(failure, Err(error()));
    cache.read(&[3, 5, 4], &mut out, load).unwrap();
    assert_eq!(out.map(f32::to_bits), [3, 1 << 31, 5, 1 << 31, 4, 1 << 31]);
    assert_eq!(reads, [3, 4, 5]);
    assert_eq!(cache.missing(&[3, 4, 5]), [0_usize; 0]);
    for i in 2..=PleSet::WAYS {
        cache
            .read(&[3 + 2 * i], &mut out[..2], |_, dst| {
                dst.fill(1.0);
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(cache.missing(&[3, 4, 5]), [3]);
}

/// V1's `kind(name)` (`src/engine/mod.rs`), which named the dispatches of a matrix: the name without its `.weight` and
/// its `blk.{N}.`. The oracle of the parts of the tables.
fn kind(name: &str) -> &str {
    let name = name.strip_suffix(".weight").unwrap_or(name);
    match name.strip_prefix("blk.") {
        Some(rest) => rest.split_once('.').map_or(rest, |(_, kind)| kind),
        None => name,
    }
}

/// The tables of the manifest's target without the tensors named in `left_out`.
fn tables(left_out: &[&str]) -> Result<(Vec<LayerWeights>, HeadWeights), AppError> {
    let target = TargetFileManifestMock::read();
    let layout = WeightsService::layout(&WeightsService::target_sources(&target))?;
    let (tensors, handles): (Vec<TensorRef>, Vec<WeightHandle>) =
        target.tensors().iter().cloned().zip(layout.into_handles()).filter(|(tensor, _)| !left_out.contains(&tensor.name())).unzip();
    TargetLoaderService::tables(target.config(), &tensors, &handles)
}

/// Every matrix and vector of the tables, in the order the cycle reads them; the indexer's that are present.
fn entries(layers: &[LayerWeights], head: &HeadWeights) -> (Vec<TargetMatrix>, Vec<TargetVector>) {
    let (mut matrices, mut vectors) = (Vec::new(), Vec::new());
    let mut hc = |hc: &HcWeights, matrices: &mut Vec<TargetMatrix>| {
        vectors.push(hc.norm());
        matrices.extend([hc.down(), hc.up()]);
    };
    let mut block_vectors = Vec::new();
    for layer in layers {
        hc(layer.hc_attn(), &mut matrices);
        hc(layer.hc_ffn(), &mut matrices);
        match layer.mixer() {
            MixerWeights::Gdn(gdn) => {
                matrices.extend([gdn.qkv_gate(), gdn.beta_alpha(), gdn.out()]);
                block_vectors.extend([gdn.conv(), gdn.dt_bias(), gdn.a(), gdn.norm()]);
            }
            MixerWeights::Qsa(qsa) => {
                matrices.extend([qsa.q(), qsa.k(), qsa.v(), qsa.output()]);
                block_vectors.extend([qsa.q_norm(), qsa.k_norm()]);
                let indexer = qsa.indexer();
                matrices.extend([indexer.q_proj(), indexer.k_proj()].into_iter().flatten());
                block_vectors.extend([indexer.q_norm(), indexer.k_norm()].into_iter().flatten());
            }
        }
        let ffn = layer.ffn();
        matrices.extend([ffn.gate_inp(), ffn.gate_shexp(), ffn.up_shexp(), ffn.gate_exps(), ffn.up_exps(), ffn.down_exps(), ffn.down_shexp()]);
        block_vectors.push(ffn.gate_inp_shexp());
        if let Some(ple) = layer.ple() {
            matrices.extend([ple.key(), ple.value()]);
            block_vectors.extend([ple.norm_key(), ple.norm_query(), ple.norm_conv(), ple.conv()]);
        }
    }
    hc(head.hc(), &mut matrices);
    matrices.push(head.output());
    vectors.extend(block_vectors);
    (matrices, vectors)
}

#[test]
fn every_loaded_tensor_is_in_one_entry_of_the_tables_with_v1_s_label() {
    let target = TargetFileManifestMock::read();
    let handles = WeightsService::layout(&WeightsService::target_sources(&target)).unwrap().into_handles();
    let (layers, head) = tables(&[]).unwrap();
    let (matrices, vectors) = entries(&layers, &head);
    assert_eq!((layers.len(), matrices.len(), vectors.len()), (40, LOADED.0, LOADED.1));
    // A matrix starts at its own place of the codes arena, a vector at its own place of the vectors arena.
    let mut by_place = BTreeMap::new();
    for (tensor, handle) in target.tensors().iter().zip(&handles) {
        let place = match *handle {
            WeightHandle::Matrix(matrix) => (true, matrix.codes_offset()),
            WeightHandle::Vector { offset, .. } => (false, offset),
        };
        assert_eq!(by_place.insert(place, (tensor.name(), *handle)), None);
    }
    for matrix in &matrices {
        let (name, handle) = by_place.remove(&(true, matrix.matrix().codes_offset())).unwrap();
        assert_eq!((handle, matrix.part()), (WeightHandle::Matrix(matrix.matrix()), kind(name)), "{name}");
    }
    for vector in &vectors {
        let (name, handle) = by_place.remove(&(false, vector.offset())).unwrap();
        assert!(matches!(handle, WeightHandle::Vector { offset, .. } if offset == vector.offset()), "{name}");
    }
    assert_eq!(by_place.len(), 0);
}

#[test]
fn the_blocks_follow_the_recurrent_layers_and_the_ple_layer() {
    let target = TargetFileManifestMock::read();
    let (layers, _) = tables(&[]).unwrap();
    for (il, layer) in layers.iter().enumerate() {
        let recurrent = match layer.mixer() {
            MixerWeights::Gdn(_) => true,
            MixerWeights::Qsa(_) => false,
        };
        assert_eq!((recurrent, layer.ple().is_some()), (target.config().recurrent()[il], il == target.config().ple().layer()), "layer {il}");
    }
}

#[test]
fn a_missing_tensor_that_v1_loads_fails_at_load() {
    for name in ["blk.0.ssm_a", "blk.1.ple_conv1d.weight", "blk.39.ffn_down_exps.weight", "output.weight", "output_hc_norm.weight"] {
        assert_eq!(tables(&[name]).err().map(|error| error.code()), Some(TARGET_WEIGHT_MISSING), "{name}");
    }
}

#[test]
fn a_missing_indexer_tensor_fails_only_when_the_indexer_reads_it() {
    let (layers, _) = tables(&["blk.3.indexer.q_proj.weight", "blk.39.indexer.k_norm.weight"]).unwrap();
    let indexer = |il: usize| {
        let qsa = match layers[il].mixer() {
            MixerWeights::Qsa(qsa) => Some(qsa),
            MixerWeights::Gdn(_) => None,
        };
        qsa.unwrap().indexer()
    };
    let code = |found: Result<(), AppError>| found.err().map(|error| error.code());
    assert_eq!(code(indexer(3).q_proj().map(drop)), Some(TARGET_WEIGHT_MISSING));
    assert_eq!(code(indexer(39).k_norm().map(drop)), Some(TARGET_WEIGHT_MISSING));
    assert_eq!(code(indexer(3).k_proj().map(drop).and(indexer(3).q_norm().map(drop)).and(indexer(39).q_proj().map(drop))), None);
}

/// The failure of a load of the manifest's target on a GPU whose kernels allow `max_threads` threads per group, with
/// the GPU calls before it. The weights service is never reached: its parallel service expects no call.
fn load_failure(max_threads: u32, context: usize) -> (AppError, Vec<GpuCall>) {
    let target = TargetFileManifestMock::read();
    let (mut gpu, calls) = gpu_service_fixture::service(max_threads, None);
    let weights = WeightsService::new(Arc::new(MockParallelService::new()));
    let failure = TargetLoaderService::new(&weights).load(&mut gpu, &target, 1, context, Vec::new(), Vec::new(), &mut |_| ()).err().unwrap();
    (failure, gpu_service_fixture::taken(&calls))
}

#[test]
fn a_context_past_the_indexer_budget_and_not_a_multiple_of_its_block_fails_before_the_kernel_checks() {
    let budget = TargetFileManifestMock::read().config().attn().indexer_top_k();
    let (failure, calls) = load_failure(256, budget + 1);
    assert_eq!(failure.code(), TARGET_CONTEXT_INVALID);
    assert_eq!(calls, Vec::new());
}

#[test]
fn a_gpu_that_allows_fewer_threads_than_gdn_step_runs_fails_before_any_buffer() {
    let (failure, calls) = load_failure(256, 256);
    assert_eq!(failure.code(), TARGET_THREADS_EXCEEDED);
    assert_eq!(calls.first(), Some(&GpuCall::Pipeline(GpuLibrary::Production, "gdn_step".to_owned())));
    assert!(!calls.iter().any(|call| matches!(call, GpuCall::Buffer(_))), "{calls:?}");
}
