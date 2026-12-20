use crate::domain::lab::lab_types::IndexerCheck;

#[test]
fn an_indexer_check_counts_differences_and_prints_as_v1() {
    let mut check = IndexerCheck::default();
    check.query(0x3F80, 0x3F80);
    check.query(0x3F80, 0x3F81);
    check.query(0x3F80, 0x3F82);
    check.block_value(7, 9);
    check.sparse_row();
    check.score(2.0, 1.5);
    check.score(4.0, 3.5);
    check.list(true);
    check.list(false);
    check.attention(0.25, 0.125);
    let expected = "IndexerCheck {\n    queries: 3,\n    query_ulps: 2,\n    query_far: 1,\n    block_values: 1,\n    block_ulps: 1,\n    \
                    block_far: 1,\n    sparse_rows: 1,\n    scores: 2,\n    score_error: 0.25,\n    list_differences: 1,\n    \
                    attention_values: 1,\n    attention_error: 0.5,\n}";
    assert_eq!(format!("{check:#?}"), expected);
}
