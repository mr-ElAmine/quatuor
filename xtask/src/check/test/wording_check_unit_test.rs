use crate::check::wording_check::WordJudge;
use crate::check::workspace_types::Workspace;

/// SHA-256 of "forbidden".
const FORBIDDEN: &str = "43ed5c457b799abe72e15e5ce574960937404f72402c5c15837044c1fc1a3a4a";

#[test]
fn a_listed_word_is_found_in_any_case_but_not_inside_a_longer_word() {
    let mut judge = WordJudge::new(FORBIDDEN);
    let found = judge.banned_words("A Forbidden-word; forbiddenly, FORBIDDEN.").expect("hashing works");
    assert_eq!(found, ["forbidden", "forbidden"]);
}

#[test]
fn the_hash_list_holds_nine_sha256_hashes() {
    let hashes = Workspace::locate().expect("the workspace is found").read("xtask/wording-hashes.txt").expect("the list exists");
    let lines: Vec<&str> = hashes.lines().collect();
    assert_eq!(lines.len(), 9);
    assert!(lines.iter().all(|line| line.len() == 64 && line.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())));
}
