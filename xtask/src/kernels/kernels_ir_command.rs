use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::slice;

use cargo_metadata::Message;

use crate::check::check_constants::BUILD_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::kernels::ir_module_types::IrModule;
use crate::kernels::metal_toolchain_types::MetalToolchain;
use crate::parity::parity_live_command::ParityLiveCommand;

/// `cargo xtask kernels-ir` (G7): the normalized IR of every kernel of the working tree, compared with the V1 reference.
pub struct KernelsIrCommand {
    workspace: Workspace,
    /// The kernel folder to check, from the root: `kernels`, or a scratch copy.
    kernels: String,
}

/// The kernels of one tree, each with its source file and normalized IR, per library.
#[derive(Default)]
struct KernelTree {
    production: BTreeMap<String, (PathBuf, String)>,
    lab: BTreeMap<String, (PathBuf, String)>,
}

impl KernelsIrCommand {
    const REFERENCE_REVISION: &str = include_str!("../../../tests/recordings/v1/REVISION").trim_ascii();

    /// The pristine V1 sources.
    const REFERENCE_SOURCES: &str = ".cache/v1-src/kernels";

    /// The reference IR, built once.
    const REFERENCE_IR: &str = ".cache/v1-ir";

    /// The compiler that built the reference IR.
    const REFERENCE_STAMP: &str = "compiler.txt";

    /// The working tree's IR, under the build folder.
    const WORKING_IR: &str = "kernels-ir";

    /// The folder of the lab library's sources, inside the kernel folder.
    const LAB_FOLDER: &str = "lab";

    /// The V1 sources whose kernels belong to the lab library.
    const LAB_SOURCES: [&str; 2] = ["lab.metal", "linear.metal"];

    /// The prefix of the lab kernels that V1 defines in `column.metal`.
    const LAB_PREFIX: &str = "column_mma_";

    /// The folder of the shared headers, inside the working tree's kernel folder; V1 keeps its headers beside its
    /// sources.
    const INCLUDE_FOLDER: &str = "include";

    /// Runs the builder, which writes `abi.h`, and reports its `OUT_DIR`.
    const ABI_BUILD: [&str; 6] = ["check", "--release", "--package", "quatuor", "--message-format=json", "--quiet"];

    /// The header the builder writes from the `abi!` invocation; the working tree's kernels include it.
    const ABI_HEADER: &str = "abi.h";

    /// The builder's compiler options (`builder/metal_compiler.rs`), without `-Werror`, its include folders and module
    /// cache. The V1 sources warn, and no warning option changes the IR.
    const FLAGS: [&str; 4] = ["-std=metal4.0", "-O3", "-Wall", "-Wextra"];

    /// Each library and its kernel list, which the unit tests of `Kernel` and `LabKernel` compare with their names.
    const LISTS: [(&str, &str); 2] = [("production", "tests/metal/kernels-production.txt"), ("lab", "tests/metal/kernels-lab.txt")];

    /// The retired diagnostic variants: the only V1 kernels the working tree may lack.
    const DELETED: [&str; 8] = [
        "column_stage_q4_k_nodecode",
        "column_stage_q4_k_nox",
        "column_frag_q4_k_rb1_noweights",
        "column_frag_q4_k_rb1_nox",
        "column_frag_q4_k_rb2_noweights",
        "column_frag_q4_k_rb2_nox",
        "expert_iq2_xxs_hx",
        "expert_iq2_xxs_hg",
    ];

    pub fn new(workspace: Workspace, kernels: String) -> Self {
        Self { workspace, kernels }
    }

    pub fn run(&self) -> Result<(), CheckError> {
        let toolchain = MetalToolchain::locate()?;
        let version = toolchain.version()?;
        let mut out = std::io::stdout();
        let reference = self.reference(&toolchain, &version)?;
        writeln!(out, "kernels-ir: {} IR in {} ({version})", Self::REFERENCE_REVISION, Self::REFERENCE_IR)
            .or_fail(|| String::from("cannot write to stdout"))?;
        let working = self.working(&toolchain)?;
        writeln!(out, "kernels-ir: {}: production library {} kernels, lab library {} kernels", self.kernels, working.production.len(), working.lab.len())
            .or_fail(|| String::from("cannot write to stdout"))?;
        self.check_lists(&working)?;
        let files: Vec<&str> = Self::LISTS.iter().map(|(_, file)| *file).collect();
        writeln!(out, "kernels-ir: the kernels of each library equal its list: {}", files.join(", ")).or_fail(|| String::from("cannot write to stdout"))?;
        let (findings, compared, absent) = self.compare(&reference, &working)?;
        if !findings.is_empty() {
            return Err(CheckError::new(format!(
                "{}\nfix: preserve each production kernel's IR as described in docs/standards/noyaux.md. Compare both versions in {}/{}/differences.",
                findings.join("\n"),
                BUILD_DIRECTORY,
                Self::WORKING_IR
            )));
        }
        writeln!(out, "kernels-ir: {compared} kernels compared with {}: identical IR", Self::REFERENCE_REVISION)
            .or_fail(|| String::from("cannot write to stdout"))?;
        let absent = if absent.is_empty() { String::from("none") } else { absent.join(", ") };
        writeln!(out, "kernels-ir: deleted diagnostic kernels absent: {absent}").or_fail(|| String::from("cannot write to stdout"))
    }

    /// Each library's kernels must equal its list of `tests/metal/`, so that the types, the lists and the libraries
    /// cannot drift apart.
    fn check_lists(&self, working: &KernelTree) -> Result<(), CheckError> {
        let mut findings = Vec::new();
        for ((library, file), built) in Self::LISTS.iter().zip([&working.production, &working.lab]) {
            let text = self.workspace.read(file)?;
            let listed: BTreeSet<&str> = text.lines().collect();
            for kernel in built.keys().filter(|kernel| !listed.contains(kernel.as_str())) {
                findings.push(format!("{kernel}: built into the {library} library, absent from {file}"));
            }
            for kernel in listed.iter().filter(|kernel| !built.contains_key(**kernel)) {
                findings.push(format!("{kernel}: listed in {file}, absent from the {library} library"));
            }
        }
        if findings.is_empty() {
            return Ok(());
        }
        Err(CheckError::new(format!(
            "{}\nfix: a kernel added, removed, renamed or moved to the other library changes its type (`Kernel` or `LabKernel`, src/domain/kernel/) and its list in tests/metal/ in the same commit.",
            findings.join("\n")
        )))
    }

    /// The reference kernels, from `.cache/v1-ir`; built there first when missing or made by another compiler.
    fn reference(&self, toolchain: &MetalToolchain, version: &str) -> Result<KernelTree, CheckError> {
        let folder = self.workspace.path(Self::REFERENCE_IR);
        let sources = self.workspace.path(Self::REFERENCE_SOURCES);
        let stamp = folder.join(Self::REFERENCE_STAMP);
        if fs::read_to_string(&stamp).ok().as_deref() != Some(version) {
            self.check_reference_sources(&sources)?;
            self.rebuild(toolchain, &sources, &folder, slice::from_ref(&sources))?;
            fs::write(&stamp, version).or_fail(|| format!("cannot write {}", stamp.display()))?;
        }
        Self::tree(&sources, &folder, false)
    }

    /// The working tree's kernels, built into `build/kernels-ir`.
    fn working(&self, toolchain: &MetalToolchain) -> Result<KernelTree, CheckError> {
        let sources = self.workspace.path(&self.kernels);
        let folder = self.workspace.path(BUILD_DIRECTORY).join(Self::WORKING_IR);
        let includes = [sources.join(Self::INCLUDE_FOLDER), self.abi_folder()?];
        self.rebuild(toolchain, &sources, &folder, &includes)?;
        Self::tree(&sources, &folder, true)
    }

    /// The folder where the builder wrote `abi.h`: cargo runs the build script and reports its `OUT_DIR`.
    fn abi_folder(&self) -> Result<PathBuf, CheckError> {
        let output = self.workspace.run("cargo", &Self::ABI_BUILD)?;
        if !output.success() {
            return Err(CheckError::new(format!("cargo {} failed:\n{}", Self::ABI_BUILD.join(" "), output.printed())));
        }
        for message in Message::parse_stream(output.stdout().as_bytes()) {
            if let Message::BuildScriptExecuted(script) = message.or_fail(|| String::from("cannot read cargo's JSON output"))? {
                let folder = script.out_dir.into_std_path_buf();
                if folder.join(Self::ABI_HEADER).is_file() {
                    return Ok(folder);
                }
            }
        }
        Err(CheckError::new(format!("cargo {} reported no build script that wrote {}", Self::ABI_BUILD.join(" "), Self::ABI_HEADER)))
    }

    /// The reference sources must be V1's, byte for byte.
    fn check_reference_sources(&self, sources: &Path) -> Result<(), CheckError> {
        let listed = self.workspace.run("git", &["ls-tree", "--name-only", Self::REFERENCE_REVISION, "kernels/"])?;
        if !listed.success() {
            return Err(CheckError::new(format!("git cannot list the kernels of {}:\n{}", Self::REFERENCE_REVISION, listed.printed())));
        }
        let names: Vec<&str> = listed.stdout().lines().filter_map(|line| line.strip_prefix("kernels/")).collect();
        let present = Self::sources(sources, "")?;
        if present.len() != names.len() {
            return Err(CheckError::new(format!(
                "{} does not hold the {} files of {}:kernels",
                Self::REFERENCE_SOURCES,
                names.len(),
                Self::REFERENCE_REVISION
            )));
        }
        for name in names {
            let object = format!("{}:kernels/{name}", Self::REFERENCE_REVISION);
            let expected = self.workspace.run("git", &["rev-parse", &object])?;
            let path = sources.join(name);
            let path = path.to_str().or_fail(|| format!("{} is not UTF-8", path.display()))?;
            let actual = self.workspace.run("git", &["hash-object", path])?;
            if !expected.success() || !actual.success() || expected.stdout() != actual.stdout() {
                return Err(CheckError::new(format!(
                    "{}/{name} differs from {object}\nfix: restore {} from the reference commit (`git archive {} kernels`).",
                    Self::REFERENCE_SOURCES,
                    Self::REFERENCE_SOURCES,
                    Self::REFERENCE_REVISION
                )));
            }
        }
        Ok(())
    }

    /// Every file under `folder` and its subfolders, relative to it, sorted.
    fn sources(folder: &Path, extension: &str) -> Result<Vec<PathBuf>, CheckError> {
        let mut found = Vec::new();
        let mut pending = vec![PathBuf::new()];
        while let Some(relative) = pending.pop() {
            let entries = fs::read_dir(folder.join(&relative)).or_fail(|| format!("cannot list {}", folder.join(&relative).display()))?;
            for entry in entries {
                let entry = entry.or_fail(|| format!("cannot list {}", folder.display()))?;
                let path = relative.join(entry.file_name());
                if entry.file_type().or_fail(|| format!("cannot read {}", path.display()))?.is_dir() {
                    pending.push(path);
                } else if extension.is_empty() || path.extension().is_some_and(|found| found == extension) {
                    found.push(path);
                }
            }
        }
        found.sort();
        Ok(found)
    }

    /// The IR file of one source: its relative path with `/` replaced, so that every source keeps its own file.
    fn ir_file(folder: &Path, source: &Path) -> PathBuf {
        let flat: Vec<String> = source.iter().map(|part| part.to_string_lossy().into_owned()).collect();
        folder.join(format!("{}.ll", flat.join(".")))
    }

    /// Compiles every `.metal` file of `sources` to `.air`, then to IR text in `folder`, emptied first. `includes` are the
    /// include folders: the working tree's shared headers and the folder of the generated `abi.h`, or the V1
    /// sources themselves.
    fn rebuild(&self, toolchain: &MetalToolchain, sources: &Path, folder: &Path, includes: &[PathBuf]) -> Result<(), CheckError> {
        if folder.exists() {
            fs::remove_dir_all(folder).or_fail(|| format!("cannot remove {}", folder.display()))?;
        }
        fs::create_dir_all(folder).or_fail(|| format!("cannot create {}", folder.display()))?;
        let mut flags: Vec<String> = Self::FLAGS.iter().map(|flag| (*flag).to_owned()).collect();
        for include in includes {
            flags.extend([String::from("-I"), include.to_string_lossy().into_owned()]);
        }
        let cache = self.workspace.path(BUILD_DIRECTORY).join("kernels-ir-modules");
        flags.push(format!("-fmodules-cache-path={}", cache.display()));
        let air = folder.join("current.air");
        for source in Self::sources(sources, "metal")? {
            toolchain.disassembled(&sources.join(&source), &flags, &air, &Self::ir_file(folder, &source))?;
        }
        fs::remove_file(&air).or_fail(|| format!("cannot remove {}", air.display()))
    }

    /// The normalized kernels of a built tree. With `split`, the sources of the lab folder form the lab library. A kernel
    /// defined twice, in one library or across the two, is an error.
    fn tree(sources: &Path, folder: &Path, split: bool) -> Result<KernelTree, CheckError> {
        let mut tree = KernelTree::default();
        for source in Self::sources(sources, "metal")? {
            let file = Self::ir_file(folder, &source);
            let text = fs::read_to_string(&file).or_fail(|| format!("cannot read {}", file.display()))?;
            let module = IrModule::parse(&text)?;
            for kernel in module.kernels() {
                if let Some((first, _)) = tree.production.get(kernel).or_else(|| tree.lab.get(kernel)) {
                    return Err(CheckError::new(format!("{kernel} is defined by {} and by {}", first.display(), source.display())));
                }
                let library = if split && source.starts_with(Self::LAB_FOLDER) { &mut tree.lab } else { &mut tree.production };
                library.insert(kernel.to_owned(), (source.clone(), module.canonical(kernel)?));
            }
        }
        Ok(tree)
    }

    /// The differences, the number of kernels compared, and the deleted kernels found absent.
    fn compare(&self, reference: &KernelTree, working: &KernelTree) -> Result<(Vec<String>, usize, Vec<&'static str>), CheckError> {
        let differences = self.workspace.path(BUILD_DIRECTORY).join(Self::WORKING_IR).join("differences");
        let mut findings = Vec::new();
        let mut compared = 0;
        let mut absent = Vec::new();
        for (kernel, (source, expected)) in &reference.production {
            let lab = Self::LAB_SOURCES.iter().any(|name| source.as_os_str() == *name) || kernel.starts_with(Self::LAB_PREFIX);
            let (wanted, library, other) = if lab { ("lab", &working.lab, &working.production) } else { ("production", &working.production, &working.lab) };
            let Some((place, actual)) = library.get(kernel) else {
                if let Some((place, _)) = other.get(kernel) {
                    findings.push(format!("{kernel} ({}): expected the {wanted} library (docs/standards/noyaux.md)", place.display()));
                } else if let Some(deleted) = Self::DELETED.iter().find(|deleted| **deleted == kernel.as_str()) {
                    absent.push(*deleted);
                } else {
                    findings.push(format!("{kernel} ({}): missing from {}", source.display(), self.kernels));
                }
                continue;
            };
            compared += 1;
            if let Some(difference) = ParityLiveCommand::first_difference(expected.as_bytes(), actual.as_bytes()) {
                fs::create_dir_all(&differences).or_fail(|| format!("cannot create {}", differences.display()))?;
                fs::write(differences.join(format!("{kernel}.v1.ll")), expected).or_fail(|| format!("cannot write the IR of {kernel}"))?;
                fs::write(differences.join(format!("{kernel}.current.ll")), actual).or_fail(|| format!("cannot write the IR of {kernel}"))?;
                findings.push(format!(
                    "{kernel} ({}): IR differs from {} at line {}\n  V1:   {}\n  current: {}",
                    place.display(),
                    Self::REFERENCE_REVISION,
                    difference.line(),
                    difference.expected(),
                    difference.actual()
                ));
            }
        }
        for (kernel, (place, _)) in working.production.iter().chain(&working.lab) {
            if !reference.production.contains_key(kernel) {
                findings.push(format!("{kernel} ({}): a kernel {} does not have", place.display(), Self::REFERENCE_REVISION));
            }
        }
        Ok((findings, compared, absent))
    }
}
