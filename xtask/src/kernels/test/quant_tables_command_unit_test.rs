use crate::kernels::quant_tables_command::QuantTablesCommand;

#[test]
fn incomplete_or_out_of_range_tables_cannot_replace_the_codebooks() {
    for values in ["1,2", "0xff,256"] {
        let source = format!("GGML_TABLE_BEGIN(uint8_t, ksigns_iq2xs, 128)\n{values},\nGGML_TABLE_END()");
        let error = QuantTablesCommand::generate(&source).unwrap_err();
        let kind = if values == "1,2" { "expected 128" } else { "out of range" };
        assert!(error.to_string().contains(kind));
    }
}
