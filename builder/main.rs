//! Writes the kernels' `abi.h` from the application's `abi!` invocation, then compiles the Metal kernels into two
//! libraries embedded in the binary: the production kernels of `kernels/`, and the lab kernels of `kernels/lab/`.

mod abi_header;

/// The application's ABI files, at their application paths: `abi!` names its helpers by `$crate::domain::kernel::…`.
/// The builder's `abi_expansion!` keeps the C tables of the expansion, from which `abi_header` writes `abi.h`.
mod domain {
    pub mod kernel {
        pub mod abi_macro {
            include!("../src/domain/kernel/abi_macro.rs");
        }

        pub mod abi_expansion_macro {
            /// Keeps the C tables of the `abi!` expansion; the application's `abi_expansion!` keeps the Rust items.
            macro_rules! abi_expansion {
                (rust { $($rust:tt)* } c { $($c:tt)* }) => {
                    $($c)*
                };
            }

            pub(crate) use abi_expansion;
        }

        pub mod kernel_abi_types {
            include!("../src/domain/kernel/kernel_abi_types.rs");
        }
    }
}

use std::env;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

/// A failed build step: its message, then the cause when a library reported one.
struct BuildError(String);

impl fmt::Debug for BuildError {
    // `main` prints its error through `Debug`, so this is the text Cargo shows.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The one conversion of a foreign failure or an empty value into a `BuildError`.
trait OrFail<T> {
    fn or_fail(self, message: &str) -> Result<T, BuildError>;
}

impl<T, E: fmt::Display> OrFail<T> for Result<T, E> {
    fn or_fail(self, message: &str) -> Result<T, BuildError> {
        match self {
            Ok(value) => Ok(value),
            Err(cause) => Err(BuildError(format!("{message}: {cause}"))),
        }
    }
}

impl<T> OrFail<T> for Option<T> {
    fn or_fail(self, message: &str) -> Result<T, BuildError> {
        match self {
            Some(value) => Ok(value),
            None => Err(BuildError(message.to_owned())),
        }
    }
}

fn main() -> Result<(), BuildError> {
    let out = PathBuf::from(env::var("OUT_DIR").or_fail("cargo sets OUT_DIR")?);
    let mut cargo = std::io::stdout();
    writeln!(cargo, "cargo:rerun-if-changed=kernels").or_fail("cannot write a cargo directive")?;
    for path in ["builder/main.rs", "builder/abi_header.rs", "src/domain/kernel/abi_macro.rs", "src/domain/kernel/kernel_abi_types.rs"] {
        writeln!(cargo, "cargo:rerun-if-changed={path}").or_fail("cannot write a cargo directive")?;
    }
    abi_header::write(&out)?;
    let compiler = metal_compiler(&mut cargo)?;
    compile(&compiler, &out, Path::new("kernels"), "quatuor.metallib")?;
    compile(&compiler, &out, Path::new("kernels/lab"), "quatuor-lab.metallib")
}

/// Compiles the `.metal` files of `folder` into the library `name`, with one call of the Metal compiler. The kernels
/// include `abi.h` from `out`.
fn compile(compiler: &Path, out: &Path, folder: &Path, name: &str) -> Result<(), BuildError> {
    let mut sources: Vec<PathBuf> = fs::read_dir(folder)
        .or_fail("the kernels folder exists")?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "metal"))
        .collect();
    sources.sort();

    let library = out.join(name);
    let status = Command::new(compiler)
        .args(["-std=metal4.0", "-O3", "-Wall", "-Wextra", "-I", "kernels", "-I"])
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
