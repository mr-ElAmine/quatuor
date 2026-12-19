use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;

/// The Metal compiler the builder uses, and the disassembler next to it.
pub struct MetalToolchain {
    compiler: PathBuf,
    disassembler: PathBuf,
}

impl MetalToolchain {
    /// The Metal toolchain component's folder, as `xcodebuild -showComponent` prints it.
    const SEARCH_PATH: &str = "Toolchain Search Path:";

    /// The builder's search: `QUATUOR_METAL`, else the component's own `metal`, else `metal` on the path.
    pub fn locate() -> Result<Self, CheckError> {
        let compiler = match std::env::var("QUATUOR_METAL") {
            Ok(path) => PathBuf::from(path),
            Err(_) => Self::component_compiler()?,
        };
        let disassembler = compiler.with_file_name("metal-opt");
        Ok(Self { compiler, disassembler })
    }

    fn component_compiler() -> Result<PathBuf, CheckError> {
        let shown = Command::new("xcodebuild").args(["-showComponent", "MetalToolchain"]).output().or_fail(|| String::from("cannot run xcodebuild"))?;
        let listing = String::from_utf8_lossy(&shown.stdout);
        for line in listing.lines() {
            if let Some(folder) = line.strip_prefix(Self::SEARCH_PATH) {
                let compiler = Path::new(folder.trim()).join("Metal.xctoolchain/usr/bin/metal");
                if compiler.is_file() {
                    return Ok(compiler);
                }
            }
        }
        Ok(PathBuf::from("metal"))
    }

    /// The first line of `metal --version`: a reference IR is valid only for the compiler that built it.
    pub fn version(&self) -> Result<String, CheckError> {
        let output = Command::new(&self.compiler).arg("--version").output().or_fail(|| format!("cannot run {}", self.compiler.display()))?;
        let text = String::from_utf8_lossy(&output.stdout);
        text.lines().next().map(str::to_owned).or_fail(|| format!("{} --version printed nothing", self.compiler.display()))
    }

    /// Compiles one source to `.air` with `flags`, then prints it as LLVM IR text into `ir`.
    pub fn disassembled(&self, source: &Path, flags: &[String], air: &Path, ir: &Path) -> Result<(), CheckError> {
        let compiled = Command::new(&self.compiler)
            .args(flags)
            .arg("-c")
            .arg(source)
            .arg("-o")
            .arg(air)
            .output()
            .or_fail(|| format!("cannot run {}", self.compiler.display()))?;
        if !compiled.status.success() {
            return Err(CheckError::new(format!("{} does not compile:\n{}", source.display(), String::from_utf8_lossy(&compiled.stderr))));
        }
        let printed =
            Command::new(&self.disassembler).arg("-S").arg(air).arg("-o").arg(ir).output().or_fail(|| format!("cannot run {}", self.disassembler.display()))?;
        if !printed.status.success() {
            return Err(CheckError::new(format!(
                "{} cannot print {}:\n{}",
                self.disassembler.display(),
                air.display(),
                String::from_utf8_lossy(&printed.stderr)
            )));
        }
        Ok(())
    }
}
