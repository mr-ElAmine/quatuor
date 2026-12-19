use crate::test::error_code_fixture::ALL;
use crate::test::error_code_fixture::TEST_CONTEXT;
use crate::test::error_code_fixture::TEST_FAILED;

#[test]
fn each_code_is_named_after_itself_and_owned_by_its_module() {
    assert_eq!(TEST_FAILED.name, "TEST_FAILED");
    assert_eq!(TEST_FAILED.owner, "quatuor::test::error_code_fixture");
}

#[test]
fn all_lists_the_codes_in_declaration_order() {
    assert_eq!(ALL, [TEST_FAILED, TEST_CONTEXT]);
}
