use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_types::RowSelection;
use crate::domain::model::model_types::TensorRef;

#[test]
fn the_manifest_gives_the_target_s_configuration() {
    let target = TargetFileManifestMock::read();
    let config = target.config();
    assert_eq!((config.layers(), config.embd(), config.vocab(), config.streams()), (40, 2048, 248_320, 4));
    assert_eq!((config.moe().experts(), config.ple().heads()), (256, 16));
}

#[test]
fn the_manifest_lists_the_trunk_and_head_tensors_in_name_order() {
    let target = TargetFileManifestMock::read();
    let names: Vec<&str> = target.tensors().iter().map(TensorRef::name).collect();
    assert!(names.is_sorted());
    assert!(names.contains(&"output.weight") && names.contains(&"blk.39.ffn_down_exps.weight"));
    assert!(!names.iter().any(|name| name.contains("token_embd") || name.starts_with("blk.40.")));
    let output = &target.tensors()[names.iter().position(|&name| name == "output.weight").unwrap()];
    assert_eq!((output.dims(), output.is_matrix()), (&[2048, 248_320][..], true));
}

#[test]
fn rows_read_as_zeros_and_repack_and_dequantize_leave_their_output() {
    let target = TargetFileManifestMock::read();
    let tensor = &target.tensors()[0];
    let (mut codes, mut scales, mut values) = (vec![7u32; 4], vec![7u16; 4], vec![7.0f32; 4]);
    target.repack(tensor, RowSelection::All, &mut codes, &mut scales).unwrap();
    target.dequantize(tensor, &mut values).unwrap();
    assert_eq!((codes, scales, values), (vec![7; 4], vec![7; 4], vec![7.0; 4]));
    let (mut row, mut rows) = (vec![7.0f32; 4], vec![7.0f32; 8]);
    target.embedding_row(3, &mut row).unwrap();
    target.ple_rows(&[1, 2], &mut rows).unwrap();
    target.prefetch(3, &[1, 2]).unwrap();
    assert_eq!((row, rows), (vec![0.0; 4], vec![0.0; 8]));
}

#[test]
fn the_vocabulary_types_the_special_tokens() {
    let target = TargetFileManifestMock::read();
    let vocabulary = target.vocabulary();
    assert_eq!((vocabulary.model(), vocabulary.pre(), vocabulary.eos(), vocabulary.types().len()), ("gpt2", "qwen4", 248_046, 248_320));
    assert_eq!(vocabulary.types()[248_046], 3);
    assert!(vocabulary.types().iter().all(|&ty| matches!(ty, 1 | 3 | 4)));
}
