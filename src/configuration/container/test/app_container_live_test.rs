use std::fs;
use std::path::Path;

use crate::application::services::model::draft_file::test::draft_file_manifest_mock::DraftFileManifestMock;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_types::TensorRef;
use crate::domain::quant::quant_types::GgmlType;
use crate::test::live_models_fixture::LiveModels;

/// What a manifest keeps of each tensor: its name, its format, its dims and whether it is a matrix.
fn shapes(tensors: &[TensorRef]) -> Vec<(&str, GgmlType, &[usize], bool)> {
    tensors.iter().map(|tensor| (tensor.name(), tensor.format(), tensor.dims(), tensor.is_matrix())).collect()
}

/// The control (3) and user-defined (4) tokens of a vocabulary's types, with their type.
fn specials(types: &[u64]) -> Vec<(usize, u64)> {
    types.iter().copied().enumerate().filter(|&(_, ty)| matches!(ty, 3 | 4)).collect()
}

/// The committed target manifest describes the target as its service reads it.
fn check_target(real: &dyn TargetFileServiceInterface) {
    let manifest = TargetFileManifestMock::read();
    assert_eq!(manifest.config(), real.config());
    assert_eq!(shapes(manifest.tensors()), shapes(real.tensors()));
    let (mock, real) = (manifest.vocabulary(), real.vocabulary());
    assert_eq!((mock.model(), mock.pre(), mock.eos(), mock.types().len()), (real.model(), real.pre(), real.eos(), real.types().len()));
    assert_eq!(specials(mock.types()), specials(real.types()));
}

/// The committed draft manifest describes the draft as its service reads it.
fn check_draft(real: &dyn DraftFileServiceInterface) {
    let manifest = DraftFileManifestMock::read(true);
    assert_eq!(manifest.config(), real.config());
    assert_eq!(shapes(manifest.tensors()), shapes(real.tensors()));
}

#[test]
#[ignore = "real models: cargo xtask manifests"]
fn generate_target_manifest() {
    let target = AppContainer::build().legacy().target_file(LiveModels::read().target()).unwrap();
    fs::create_dir_all(Path::new(TargetFileManifestMock::PATH).parent().unwrap()).unwrap();
    fs::write(TargetFileManifestMock::PATH, TargetFileManifestMock::manifest(target.model(), target.vocabulary().types())).unwrap();
    check_target(&target);
}

#[test]
#[ignore = "real models: cargo xtask manifests"]
fn generate_draft_manifest() {
    let models = LiveModels::read();
    let draft = AppContainer::build().legacy().draft_file(models.draft(), true).unwrap();
    let config = fs::read(models.draft().join("config.json")).unwrap();
    fs::create_dir_all(Path::new(DraftFileManifestMock::PATH).parent().unwrap()).unwrap();
    fs::write(DraftFileManifestMock::PATH, DraftFileManifestMock::manifest(&config, draft.tensors())).unwrap();
    check_draft(&draft);
}

#[test]
#[ignore = "real models: make live"]
fn the_committed_manifests_describe_the_models() {
    let (models, container) = (LiveModels::read(), AppContainer::build());
    check_target(&container.legacy().target_file(models.target()).unwrap());
    check_draft(&container.legacy().draft_file(models.draft(), true).unwrap());
}
