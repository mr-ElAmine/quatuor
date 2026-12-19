//! Writes the kernels' `abi.h` from the application's `abi!` invocation, then compiles the Metal kernels into two
//! libraries embedded in the binary: the production kernels of `kernels/production/`, and the lab kernels of
//! `kernels/lab/`.

mod abi_header;
mod metal_compiler;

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
use std::io::Write;
use std::path::PathBuf;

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
    for path in
        ["builder/main.rs", "builder/abi_header.rs", "builder/metal_compiler.rs", "src/domain/kernel/abi_macro.rs", "src/domain/kernel/kernel_abi_types.rs"]
    {
        writeln!(cargo, "cargo:rerun-if-changed={path}").or_fail("cannot write a cargo directive")?;
    }
    abi_header::write(&out)?;
    metal_compiler::compile_all(&out, &mut cargo)
}
