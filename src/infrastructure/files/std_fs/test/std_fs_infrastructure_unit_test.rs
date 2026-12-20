use std::fs;

use rstest::rstest;
use tempfile::TempDir;

use crate::domain::files::files_types::FilePath;
use crate::domain::interface::infrastructure::files_infrastructure_interface::FilesInfrastructureInterface;
use crate::infrastructure::files::files_error_code::FILES_READ_FAILED;
use crate::infrastructure::files::files_error_code::FILES_WRITE_FAILED;
use crate::infrastructure::files::std_fs::std_fs_infrastructure::StdFsInfrastructure;

#[test]
fn append_line_creates_the_folders_and_appends() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("mesures").join("journal.jsonl");
    let file = FilePath::new(path.clone());
    StdFsInfrastructure.append_line(&file, "{\"a\":1}").unwrap();
    StdFsInfrastructure.append_line(&file, "{\"b\":2}").unwrap();
    assert_eq!(fs::read_to_string(path).unwrap(), "{\"a\":1}\n{\"b\":2}\n");
}

#[rstest]
#[case::parent_is_a_file("blocker/journal.jsonl", "cannot create ")]
#[case::path_is_a_folder("blocker-folder", "cannot open ")]
fn append_line_fails_with_its_code(#[case] name: &str, #[case] context: &str) {
    let folder = TempDir::new().unwrap();
    fs::write(folder.path().join("blocker"), "").unwrap();
    fs::create_dir(folder.path().join("blocker-folder")).unwrap();
    let error = StdFsInfrastructure.append_line(&FilePath::new(folder.path().join(name)), "line").unwrap_err();
    assert_eq!(error.code(), FILES_WRITE_FAILED);
    assert!(error.report_inline().starts_with(context));
}

#[test]
fn a_writer_empties_its_file_and_keeps_its_lines_until_a_flush() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("record.jsonl");
    fs::write(&path, "old\n").unwrap();
    let mut writer = StdFsInfrastructure.create_writer(&FilePath::new(path.clone())).unwrap();
    writer.write_line("{\"a\":1}").unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), "");
    writer.write_line("{\"b\":2}").unwrap();
    writer.flush().unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), "{\"a\":1}\n{\"b\":2}\n");
}

#[test]
fn a_writer_in_a_missing_folder_fails_with_its_code() {
    let folder = TempDir::new().unwrap();
    let error = StdFsInfrastructure.create_writer(&FilePath::new(folder.path().join("missing").join("record.jsonl"))).err().unwrap();
    assert_eq!(error.code(), FILES_WRITE_FAILED);
    assert!(error.report_inline().starts_with("cannot create "));
}

#[test]
fn read_gives_the_bytes_of_a_file_and_names_a_missing_one() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("config.json");
    fs::write(&path, "{}").unwrap();
    assert_eq!(StdFsInfrastructure.read(&FilePath::new(path)).unwrap(), b"{}");
    let missing = FilePath::new(folder.path().join("missing.json"));
    let error = StdFsInfrastructure.read(&missing).unwrap_err();
    assert_eq!(error.code(), FILES_READ_FAILED);
    assert_eq!(error.report_inline(), format!("cannot read {missing}: No such file or directory (os error 2)"));
}
