use crate::application::services::model::draft_file::test::draft_file_manifest_mock::DraftFileManifestMock;
use crate::domain::interface::services::draft_file_service_interface::DraftFileServiceInterface;
use crate::domain::model::model_types::TensorRef;
use crate::domain::quant::quant_types::GgmlType;

#[test]
fn the_manifest_gives_the_draft_s_configuration() {
    let draft = DraftFileManifestMock::read(true);
    let config = draft.config();
    assert_eq!((config.layers(), config.embd(), config.heads(), config.kv_heads(), config.head(), config.ffn()), (5, 2048, 16, 2, 128, 6144));
    assert_eq!((config.targets(), config.window()), (&[19, 23, 27, 31, 35][..], 2048));
}

#[test]
fn the_manifest_lists_the_tensors_in_name_order_q8_0_where_v1_quantizes() {
    let draft = DraftFileManifestMock::read(true);
    let names: Vec<&str> = draft.tensors().iter().map(TensorRef::name).collect();
    assert!(names.is_sorted());
    for tensor in draft.tensors() {
        let quantized = tensor.is_matrix() && !tensor.name().contains("codebook");
        assert_eq!(tensor.format(), if quantized { GgmlType::Q8_0 } else { GgmlType::Bf16 }, "{}", tensor.name());
    }
    assert!(draft.tensors().iter().any(|tensor| tensor.format() == GgmlType::Q8_0));
    assert!(DraftFileManifestMock::read(false).tensors().iter().all(|tensor| tensor.format() == GgmlType::Bf16));
}

#[test]
fn the_tensors_read_as_zeros_and_repack_leaves_its_output() {
    let draft = DraftFileManifestMock::read(true);
    let codebook = draft.tensors().iter().find(|tensor| tensor.name().contains("predecessor_codebook")).unwrap();
    let bytes = draft.bytes(codebook);
    assert_eq!(bytes.len(), codebook.dims().iter().product::<usize>() * 2);
    assert!(bytes[..4096].iter().chain(&bytes[bytes.len() - 4096..]).all(|&byte| byte == 0));
    let (mut codes, mut scales) = (vec![7u32; 4], vec![7u16; 4]);
    draft.repack(codebook, &mut codes, &mut scales).unwrap();
    assert_eq!((codes, scales), (vec![7; 4], vec![7; 4]));
}
