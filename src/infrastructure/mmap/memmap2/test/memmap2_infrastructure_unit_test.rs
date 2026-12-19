use std::fs;

use tempfile::TempDir;

use crate::domain::files::files_types::FilePath;
use crate::domain::files::files_types::MapAdvice;
use crate::domain::interface::infrastructure::mmap_infrastructure_interface::MmapInfrastructureInterface;
use crate::infrastructure::mmap::memmap2::memmap2_infrastructure::Memmap2Infrastructure;
use crate::infrastructure::mmap::mmap_error_code::MMAP_OPEN_FAILED;

#[test]
fn open_maps_every_byte_of_the_file_and_takes_read_ahead_advice() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("shard.gguf");
    fs::write(&path, b"GGUF\x03\0\0\0").unwrap();
    let region = Memmap2Infrastructure.open(&FilePath::new(path)).unwrap();
    assert_eq!(region.bytes(), b"GGUF\x03\0\0\0");
    assert_eq!(region.advise(4..8, MapAdvice::WillNeed), Ok(()));
}

#[test]
fn a_missing_file_fails_with_v1_s_text_and_the_system_cause() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("missing.gguf");
    let error = Memmap2Infrastructure.open(&FilePath::new(path.clone())).err().unwrap();
    assert_eq!(error.code(), MMAP_OPEN_FAILED);
    assert_eq!(error.report_inline(), format!("cannot open {}: No such file or directory (os error 2)", path.display()));
}
