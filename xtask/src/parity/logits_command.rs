use std::collections::BTreeMap;
use std::fs;
use std::fs::File;
use std::io::Write;
use std::process::Command;
use std::process::Stdio;

use sha2::Digest;
use sha2::Sha256;

use crate::check::check_constants::BUILD_DIRECTORY;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::workspace_types::Workspace;
use crate::parity::local_models_types::LocalModels;

/// `cargo xtask logits` (G3): `lab top --dump` on the three V1 texts, in default and `--float-dense` modes, with
/// the sha256 of each dump and each stdout compared with V1's.
pub struct LogitsCommand {
    workspace: Workspace,
    /// The binary to run, from the root.
    binary: String,
}

impl LogitsCommand {
    /// The texts of the V1 scenarios, read as files by `lab top --text`.
    const INPUTS: &str = "tests/recordings/v1/inputs";

    const TEXTS: [&str; 3] = ["paragraph-f", "prompt-f", "system-g"];

    /// Each mode's name in the file names, and its option.
    const MODES: [(&str, Option<&str>); 2] = [("default", None), ("float-dense", Some("--float-dense"))];

    /// The sha256 of V1's dumps and stdouts.
    const EXPECTED: &str = "tests/logits/v1/SHA256SUMS";

    /// The dumps and stdouts, under the build folder.
    const OUTPUT: &str = "logits";

    pub fn new(workspace: Workspace, binary: String) -> Self {
        Self { workspace, binary }
    }

    /// `SHA256SUMS`: file name to its hash.
    fn expected(&self) -> Result<BTreeMap<String, String>, CheckError> {
        let mut sums = BTreeMap::new();
        for line in self.workspace.read(Self::EXPECTED)?.lines().filter(|line| !line.is_empty()) {
            let (hash, name) = line.split_once("  ").or_fail(|| format!("{}: unreadable line `{line}`", Self::EXPECTED))?;
            sums.insert(name.to_owned(), hash.to_owned());
        }
        Ok(sums)
    }

    pub fn sha256(bytes: &[u8]) -> String {
        Self::hex(&Sha256::digest(bytes))
    }

    pub(super) fn hex(digest: &[u8]) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        digest.iter().flat_map(|byte| [DIGITS[usize::from(byte >> 4)], DIGITS[usize::from(byte & 15)]]).map(char::from).collect()
    }

    pub fn run(&self) -> Result<(), CheckError> {
        let models = LocalModels::read(&self.workspace)?;
        let binary = self.workspace.path(&self.binary);
        if !binary.is_file() {
            return Err(CheckError::new(format!("{} is missing\nfix: run `make release`.", self.binary)));
        }
        let expected = self.expected()?;
        let folder = self.workspace.path(BUILD_DIRECTORY).join(Self::OUTPUT);
        if folder.exists() {
            fs::remove_dir_all(&folder).or_fail(|| format!("cannot remove {}", folder.display()))?;
        }
        fs::create_dir_all(&folder).or_fail(|| format!("cannot create {}", folder.display()))?;
        let mut out = std::io::stdout();
        let mut findings = Vec::new();
        for text in Self::TEXTS {
            for (mode, option) in Self::MODES {
                let dump = folder.join(format!("{text}.{mode}.f32"));
                let printed = folder.join(format!("{text}.{mode}.stdout"));
                let stdout = File::create(&printed).or_fail(|| format!("cannot create {}", printed.display()))?;
                let input = self.workspace.path(Self::INPUTS).join(format!("{text}.txt"));
                let mut command = Command::new(&binary);
                command.args(["lab", "top", "--target", models.target(), "--text"]).arg(&input).arg("--dump").arg(&dump);
                command.args(["--journal", "/dev/null"]).args(option).current_dir(&folder).stdout(Stdio::from(stdout));
                let status = command.status().or_fail(|| format!("cannot run {}", binary.display()))?;
                if !status.success() {
                    return Err(CheckError::new(format!("{} lab top failed on {text} ({mode})", self.binary)));
                }
                let mut verdicts = Vec::new();
                for file in [&dump, &printed] {
                    let name = file.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned());
                    let want = expected.get(&name).or_fail(|| format!("{} has no line for {name}", Self::EXPECTED))?;
                    let got = Self::sha256(&fs::read(file).or_fail(|| format!("cannot read {}", file.display()))?);
                    if &got == want {
                        verdicts.push(format!("{name} identical"));
                    } else {
                        verdicts.push(format!("{name} DIFFERENT"));
                        findings.push(format!("{name}: sha256 {got}, V1 {want}"));
                    }
                }
                writeln!(out, "logits: {}", verdicts.join(", ")).or_fail(|| String::from("cannot write to stdout"))?;
            }
        }
        if !findings.is_empty() {
            return Err(CheckError::new(format!(
                "{}\nfix: the dumps are in {}/{}; compare them float by float with V1's in .cache/v1-logits to find the first differing row.",
                findings.join("\n"),
                BUILD_DIRECTORY,
                Self::OUTPUT
            )));
        }
        writeln!(out, "logits: all {} dumps and stdouts are bit-identical to V1", Self::TEXTS.len() * Self::MODES.len())
            .or_fail(|| String::from("cannot write to stdout"))
    }
}
