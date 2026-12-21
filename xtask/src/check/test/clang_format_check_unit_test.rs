use std::path::Path;
use std::path::PathBuf;

use crate::check::clang_format_check::ClangFormatCheck;

#[test]
fn the_metal_sources_and_headers_of_kernels_are_checked() {
    let files: Vec<PathBuf> = [
        ".clang-format",
        "kernels/include/common.h",
        "kernels/lab/lab.metal",
        "kernels/production/model.metal",
        "src/domain/kernel/kernel_abi_types.rs",
        "xtask/src/kernels/quant_tables_command.rs",
        "tests/fixture.h",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect();
    assert_eq!(
        ClangFormatCheck::sources(&files),
        [Path::new("kernels/include/common.h"), Path::new("kernels/lab/lab.metal"), Path::new("kernels/production/model.metal")]
    );
}
