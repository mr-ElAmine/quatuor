use crate::application::services::model::target::target_error_code::TARGET_INDEXER_OFF;
use crate::application::services::model::target::test::target_model_fixture;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::kernel::kernel_abi_types::IDX_BLOCK;
use crate::domain::kernel::kernel_abi_types::IDX_DIM;
use crate::domain::kernel::kernel_abi_types::IDX_HEADS;

#[test]
fn the_indexer_check_fails_with_v1_s_text_when_the_context_keeps_the_indexer_off() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 1, 2048);
    model.cycle(&mut gpu, &target_model_fixture::clock(), &[(0, 1)], false, Heads::Last).unwrap();
    let refused = model.check_indexer(&gpu, 0, 1, &[0]);
    assert_eq!(target_model_fixture::failure(refused), (TARGET_INDEXER_OFF, String::from("Error: the indexer runs past 2048 positions")));
}

#[test]
fn the_indexer_check_compares_every_query_block_key_and_eighth_row_attention() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 1, 2304);
    let rows: Vec<(usize, u32)> = (1..=9).map(|token| (0, token)).collect();
    model.cycle(&mut gpu, &target_model_fixture::clock(), &rows, false, Heads::Last).unwrap();
    let check = model.check_indexer(&gpu, 0, 16, &(0..9).collect::<Vec<_>>()).unwrap();
    // The mock runs no kernel: every buffer the check reads holds +0.0. The CPU's norm and rotation of a zero head
    // give -0.0 where a factor is negative, and V1 compares bf16 bits: 56 query values and 8 block key values differ.
    // Rows 0 and 8 get the attention check; no row has passed IDX_TOP complete blocks.
    let (queries, blocks) = (9 * IDX_HEADS * IDX_DIM, 16 / IDX_BLOCK * IDX_DIM);
    let attention = 2 * model.config.attn().heads() * model.config.attn().head();
    let expected = format!(
        "IndexerCheck {{ queries: {queries}, query_ulps: 56, query_far: 56, block_values: {blocks}, block_ulps: 8, block_far: 8, sparse_rows: 0, \
         scores: 0, score_error: 0.0, list_differences: 0, attention_values: {attention}, attention_error: 0.0 }}"
    );
    assert_eq!(format!("{check:?}"), expected);
}
