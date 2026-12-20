use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::Arc;

use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::application::services::infrastructure::parallel::test::parallel_mock::MockParallelService;
use crate::application::services::model::draft_file::test::draft_file_manifest_mock::DraftFileManifestMock;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::application::services::model::weights::test::weights_draft_mock::WeightsDraftMock;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::services::model::weights::weights_types::WeightHandle;
use crate::application::services::model::weights::weights_types::WeightLayout;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::application::services::model::weights::weights_types::WeightSource;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_types::TensorRef;
use crate::domain::quant::quant_types::GgmlType;
use crate::test::error_code_fixture::TEST_FAILED;
use crate::test::recordings_fixture::recording;

/// The draft's head keeps the tokens below this id, and the control and user-defined tokens (V1's `--draft-vocab`).
const DRAFT_VOCAB: usize = 65_536;

/// The token types of the control and user-defined tokens.
const SPECIAL_TYPES: [u64; 2] = [3, 4];

fn matrices(layout: &WeightLayout) -> Vec<WeightMatrix> {
    layout
        .handles()
        .iter()
        .filter_map(|handle| match handle {
            WeightHandle::Matrix(matrix) => Some(*matrix),
            WeightHandle::Vector { .. } => None,
        })
        .collect()
}

/// The start of every tensor in each arena of `layout`, by the arena's byte length.
fn places(layout: &WeightLayout) -> [(usize, BTreeSet<usize>); 3] {
    let (codes, scales, vectors) = layout.lengths();
    let vector_offsets = layout
        .handles()
        .iter()
        .filter_map(|handle| match handle {
            WeightHandle::Vector { offset, .. } => Some(*offset),
            WeightHandle::Matrix(_) => None,
        })
        .collect();
    [
        (codes, matrices(layout).iter().map(WeightMatrix::codes_offset).collect()),
        (scales, matrices(layout).iter().map(WeightMatrix::scales_offset).collect()),
        (vectors, vector_offsets),
    ]
}

/// A parallel service that runs the jobs in order on the calling thread, then reports them all done.
fn in_order() -> MockParallelService {
    let mut parallel = MockParallelService::new();
    parallel.expect_for_each_disjoint().times(1).returning(|jobs, work, progress| {
        let total = jobs.len();
        for (number, (codes, scales)) in jobs.into_iter().enumerate() {
            work(number, codes, scales)?;
        }
        progress(total, total);
        Ok(())
    });
    parallel
}

/// Two draft matrices, `Q8_0` and bfloat16, and two vectors between them, each stored after the previous one.
fn draft_tensors() -> Vec<TensorRef> {
    let shapes: [(&str, Vec<usize>, bool); 4] =
        [("a.weight", vec![256, 40], true), ("b.norm", vec![100], true), ("c.weight", vec![512, 8], false), ("d.weight", vec![256], false)];
    let mut offset = 0;
    shapes
        .into_iter()
        .map(|(name, dims, quantize)| {
            let size = dims.iter().product::<usize>() * 2;
            offset += size;
            TensorRef::draft(name.to_owned(), dims, quantize, offset - size..offset)
        })
        .collect()
}

#[test]
fn the_layouts_of_the_two_manifests_place_a_tensor_at_every_offset_that_v1_binds() {
    let bound: BTreeMap<usize, BTreeSet<usize>> = serde_json::from_str(&recording("weight-binds.json")).unwrap();
    let target = TargetFileManifestMock::read();
    let draft = DraftFileManifestMock::read(true);
    let types = target.vocabulary().types();
    let head: Vec<u32> = (0..target.config().vocab()).filter(|&id| id < DRAFT_VOCAB || SPECIAL_TYPES.contains(&types[id])).map(|id| id as u32).collect();
    let target_layout = WeightsService::layout(&WeightsService::target_sources(&target)).unwrap();
    let draft_layout = WeightsService::layout(&WeightsService::draft_sources(&draft, &target, &head).unwrap()).unwrap();
    let placed: BTreeMap<usize, BTreeSet<usize>> = places(&target_layout).into_iter().chain(places(&draft_layout)).collect();
    assert_eq!(placed.keys().collect::<Vec<_>>(), bound.keys().collect::<Vec<_>>(), "the six arena lengths");
    for (length, offsets) in &bound {
        let missing: Vec<&usize> = offsets.difference(&placed[length]).collect();
        assert!(missing.is_empty(), "the arena of {length} bytes places no tensor at {missing:?}");
    }
}

#[test]
fn the_split_gives_each_matrix_and_expert_its_own_slices_at_its_place() {
    let target = TargetFileManifestMock::read();
    let tensors = [
        TensorRef::target("blk.0.ffn_gate_exps.weight".to_owned(), GgmlType::Iq2Xxs, vec![256, 40, 3], 0, 0..0),
        TensorRef::target("blk.0.ffn_norm.weight".to_owned(), GgmlType::F32, vec![64], 0, 0..0),
        TensorRef::target("blk.0.ffn_up_shexp.weight".to_owned(), GgmlType::Q4K, vec![512, 32], 0, 0..0),
    ];
    let sources: Vec<WeightSource<'_>> = tensors.iter().map(|tensor| WeightSource::Target(&target, tensor)).collect();
    let layout = WeightsService::layout(&sources).unwrap();
    let (codes_length, scales_length, _) = layout.lengths();
    let (mut codes, mut scales) = (vec![0_u32; codes_length / 4], vec![0_u16; scales_length / 2]);
    let mut jobs = WeightsService::split(&layout, &mut codes, &mut scales).unwrap();
    assert_eq!(jobs.iter().map(|(codes, scales)| (codes.len(), scales.len())).collect::<Vec<_>>(), [(1024, 64), (1024, 64), (1024, 64), (2304, 0)]);
    for (mark, (codes, scales)) in (1..).zip(&mut jobs) {
        codes.iter_mut().for_each(|word| *word += mark);
        scales.iter_mut().for_each(|scale| *scale += mark as u16);
    }
    let [experts, shared] = matrices(&layout)[..] else { panic!("two matrices") };
    let mut expected_codes = vec![0_u32; codes.len()];
    let mut expected_scales = vec![0_u16; scales.len()];
    for expert in 0..3 {
        expected_codes[experts.codes_offset() / 4 + expert * 1024..][..1024].fill(expert as u32 + 1);
        expected_scales[experts.scales_offset() / 2 + expert * 64..][..64].fill(expert as u16 + 1);
    }
    expected_codes[shared.codes_offset() / 4..][..2304].fill(4);
    assert_eq!((shared.codes_offset(), shared.scales_offset()), (3 * 1024 * 4, 0));
    assert_eq!((codes, scales), (expected_codes, expected_scales));
}

#[test]
fn a_load_repacks_each_matrix_into_its_arena_converts_each_vector_and_reports_the_jobs() {
    let (mut gpu, _) = gpu_service_fixture::service(1024, None);
    let settled = gpu.settle(None).unwrap();
    let file = WeightsDraftMock::new(draft_tensors(), "");
    let sources: Vec<WeightSource<'_>> = file.tensors().iter().map(|tensor| WeightSource::Draft(&file, tensor)).collect();
    let mut lines = Vec::new();
    let arenas = WeightsService::new(Arc::new(in_order())).load(&gpu, &settled, &sources, &mut |line| lines.push(line.to_owned())).unwrap();
    let (codes, scales, vectors, handles) = arenas.into_parts();
    assert_eq!(handles, WeightsService::layout(&sources).unwrap().into_handles());
    let mut expected_codes = vec![0_u32; gpu.buffer_length(&codes) / 4];
    let mut expected_vectors = vec![0.0_f32; gpu.buffer_length(&vectors) / 4];
    for (tensor, handle) in file.tensors().iter().zip(&handles) {
        match *handle {
            WeightHandle::Matrix(matrix) => expected_codes[matrix.codes_offset() / 4..][..matrix.words()].fill(file.mark(tensor)),
            WeightHandle::Vector { offset, count } => expected_vectors[offset / 4..][..count].fill(1.0),
        }
    }
    assert_eq!(gpu.read::<u32>(&codes, &settled), expected_codes);
    assert_eq!(gpu.read::<f32>(&vectors, &settled), expected_vectors);
    assert_eq!(gpu.buffer_length(&scales), 256);
    assert_eq!(lines, ["\rweights 2/2"]);
}

#[test]
fn a_failed_repack_ends_the_load_with_its_error() {
    let (mut gpu, _) = gpu_service_fixture::service(1024, None);
    let settled = gpu.settle(None).unwrap();
    let file = WeightsDraftMock::new(draft_tensors(), "c.weight");
    let sources: Vec<WeightSource<'_>> = file.tensors().iter().map(|tensor| WeightSource::Draft(&file, tensor)).collect();
    let failure = WeightsService::new(Arc::new(in_order())).load(&gpu, &settled, &sources, &mut |_| ()).err().unwrap();
    assert_eq!(failure, AppError::new(TEST_FAILED, "cannot repack c.weight"));
}
