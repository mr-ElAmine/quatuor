//! Compiles the Metal kernels into the two libraries embedded in the binary: `kernels/production/` into
//! `quatuor.metallib`, and `kernels/lab/` into `quatuor-lab.metallib`. Both include the shared headers of
//! `kernels/include/` and the generated `abi.h`.

use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use crate::BuildError;
use crate::OrFail;

/// The folder of the headers the two libraries share.
const INCLUDE: &str = "kernels/include";

/// The libraries: the folder of their `.metal` sources, and their file name.
const LIBRARIES: [(&str, &str); 2] = [("kernels/production", "quatuor.metallib"), ("kernels/lab", "quatuor-lab.metallib")];

/// Compiles every library into `out`, where `abi.h` already is.
pub(crate) fn compile_all(out: &Path, cargo: &mut impl Write) -> Result<(), BuildError> {
    let compiler = metal_compiler(cargo)?;
    for (folder, name) in LIBRARIES {
        compile(&compiler, out, Path::new(folder), name)?;
    }
    Ok(())
}

/// Compiles the `.metal` files of `folder` into the library `name`, with one call of the Metal compiler. The kernels
/// include the shared headers and `abi.h` from `out`.
fn compile(compiler: &Path, out: &Path, folder: &Path, name: &str) -> Result<(), BuildError> {
    let mut sources: Vec<PathBuf> = fs::read_dir(folder)
        .or_fail("the kernels folder exists")?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "metal"))
        .collect();
    sources.sort();

    let library = out.join(name);
    let status = Command::new(compiler)
        .args(["-std=metal4.0", "-O3", "-Wall", "-Wextra", "-Werror", "-I", INCLUDE, "-I"])
        .arg(out)
        .arg(format!("-fmodules-cache-path={}", out.join("metal-modules").display()))
        .args(&sources)
        .arg("-o")
        .arg(&library)
        .status()
        .or_fail("the Metal compiler runs: the Xcode Metal toolchain is required")?;
    if status.success() { Ok(()) } else { Err(BuildError(format!("the Metal kernels of {} do not compile", folder.display()))) }
}

/// The Metal compiler of the Metal toolchain component.
///
/// The `metal` of the default Xcode toolchain is a shim that can report the component
/// missing although `xcodebuild -showComponent` lists it installed, so the compiler is
/// taken from the component's own folder. `QUATUOR_METAL` overrides the search.
fn metal_compiler(cargo: &mut impl Write) -> Result<PathBuf, BuildError> {
    writeln!(cargo, "cargo:rerun-if-env-changed=QUATUOR_METAL").or_fail("cannot write a cargo directive")?;
    if let Ok(path) = env::var("QUATUOR_METAL") {
        return Ok(PathBuf::from(path));
    }
    let shown = Command::new("xcodebuild").args(["-showComponent", "MetalToolchain"]).output().or_fail("xcodebuild runs: Xcode is required")?;
    let text = String::from_utf8_lossy(&shown.stdout);
    let component = text
        .lines()
        .find_map(|line| line.strip_prefix("Toolchain Search Path:"))
        .map(|dir| PathBuf::from(dir.trim()).join("Metal.xctoolchain/usr/bin/metal"))
        .filter(|path| path.exists());
    Ok(component.unwrap_or_else(|| PathBuf::from("metal")))
}
