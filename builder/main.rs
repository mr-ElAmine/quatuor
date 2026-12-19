//! Compiles the Metal kernels of `kernels/` into one library embedded in the binary.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=builder/main.rs");

    let mut sources: Vec<PathBuf> = fs::read_dir("kernels")
        .expect("the kernels folder exists")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "metal"))
        .collect();
    sources.sort();

    let library = out.join("quatuor.metallib");
    let status = Command::new(metal_compiler())
        .args(["-std=metal4.0", "-O3", "-Wall", "-Wextra", "-I", "kernels"])
        .arg(format!("-fmodules-cache-path={}", out.join("metal-modules").display()))
        .args(&sources)
        .arg("-o")
        .arg(&library)
        .status()
        .expect("the Metal compiler runs: the Xcode Metal toolchain is required");
    assert!(status.success(), "the Metal kernels do not compile");
}

/// The Metal compiler of the Metal toolchain component.
///
/// The `metal` of the default Xcode toolchain is a shim that can report the component
/// missing although `xcodebuild -showComponent` lists it installed, so the compiler is
/// taken from the component's own folder. `QUATUOR_METAL` overrides the search.
fn metal_compiler() -> PathBuf {
    println!("cargo:rerun-if-env-changed=QUATUOR_METAL");
    if let Ok(path) = env::var("QUATUOR_METAL") {
        return PathBuf::from(path);
    }
    let shown = Command::new("xcodebuild").args(["-showComponent", "MetalToolchain"]).output().expect("xcodebuild runs: Xcode is required");
    let text = String::from_utf8_lossy(&shown.stdout);
    let component = text
        .lines()
        .find_map(|line| line.strip_prefix("Toolchain Search Path:"))
        .map(|dir| PathBuf::from(dir.trim()).join("Metal.xctoolchain/usr/bin/metal"))
        .filter(|path| path.exists());
    component.unwrap_or_else(|| PathBuf::from("metal"))
}
