use crate::parity::parity_live_command::ParityLiveCommand;

#[test]
fn equal_files_have_no_difference() {
    assert!(ParityLiveCommand::first_difference(b"{\"a\":1}\n{\"b\":2}\n", b"{\"a\":1}\n{\"b\":2}\n").is_none());
}

#[test]
fn the_first_differing_line_is_named() {
    let difference = ParityLiveCommand::first_difference(b"one\ntwo\nthree\n", b"one\ntwo\nthrow\n").expect("the files differ");
    assert_eq!((difference.line(), difference.expected(), difference.actual()), (3, "three", "throw"));
}

#[test]
fn a_shorter_file_differs_where_it_ends() {
    let difference = ParityLiveCommand::first_difference(b"one\ntwo\n", b"one\n").expect("the files differ");
    assert_eq!((difference.line(), difference.expected(), difference.actual()), (2, "two", "<empty>"));
}

#[test]
fn a_file_without_its_final_newline_differs_at_that_line() {
    let difference = ParityLiveCommand::first_difference(b"one\ntwo\n", b"one\ntwo").expect("the files differ");
    assert_eq!((difference.line(), difference.expected(), difference.actual()), (3, "<empty>", "<end of file>"));
}

#[test]
fn a_long_line_is_cut() {
    let long = "x".repeat(300);
    let difference = ParityLiveCommand::first_difference(long.as_bytes(), b"y").expect("the files differ");
    assert_eq!(difference.expected().len(), 243);
}
