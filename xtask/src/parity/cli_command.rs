use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use crate::bench::machine_types::Machine;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::parity::local_models_types::LocalModels;
use crate::parity::parity_live_command::ParityLiveCommand;

pub struct CliCommand;

impl CliCommand {
    fn compare(actual: &[u8], expected: &[u8], name: &str) -> Checked {
        if actual == expected {
            return Ok(());
        }
        let index = actual.iter().zip(expected).position(|(a, b)| a != b).unwrap_or(actual.len().min(expected.len()));
        Err(CheckError::new(format!("{name} differs from V1 at byte {index}")))
    }

    fn call(binary: &Path, args: &[&str], folder: &Path) -> Checked<Output> {
        Command::new(binary).args(args).stdin(Stdio::null()).current_dir(folder).output().or_fail(|| format!("cannot run {} {args:?}", binary.display()))
    }

    fn golden(workspace: &Workspace, args: &[&str], expected: &[u8]) -> Checked {
        let output = Self::call(&workspace.path(ParityLiveCommand::BINARY), args, &workspace.path("."))?;
        CheckError::require(output.status.success() && output.stderr.is_empty(), format!("failed {args:?}: {}", String::from_utf8_lossy(&output.stderr)))?;
        Self::compare(&output.stdout, expected, &args.join(" "))
    }

    pub(super) fn help(workspace: &Workspace) -> Checked {
        for option in ["--version", "-V"] {
            Self::golden(workspace, &[option], concat!("quatuor ", env!("CARGO_PKG_VERSION"), "\n").as_bytes())?;
        }
        let paths = workspace.files_in("tests/cli/v1/help", "txt")?;
        CheckError::require(!paths.is_empty(), "no CLI help corpus")?;
        for path in paths {
            let name = path.file_stem().and_then(|x| x.to_str()).or_fail(|| format!("invalid fixture {}", path.display()))?;
            let mut args = if name == "quatuor" { Vec::new() } else { name.split('-').collect() };
            args.push("--help");
            Self::golden(workspace, &args, &fs::read(workspace.path(&path))?)?;
        }
        Ok(())
    }

    pub fn run(workspace: &Workspace, goldens_only: bool) -> Checked {
        Machine::new(workspace).refuse_busy()?;
        let models = LocalModels::read(workspace)?;
        let binary = workspace.path(ParityLiveCommand::BINARY);
        Self::help(workspace)?;
        let temp = tempfile::tempdir_in(workspace.path("build"))?;
        symlink(workspace.path(models.target()), temp.path().join("target"))?;
        symlink(workspace.path("tests"), temp.path().join("tests"))?;
        let paths = workspace.files_in("tests/cli/v1/errors", "txt")?;
        CheckError::require(!paths.is_empty(), "no CLI error corpus")?;
        for path in paths {
            let expected = workspace.read(&path)?;
            let line = expected.lines().next().or_fail(|| format!("empty fixture {}", path.display()))?;
            let words = line.strip_prefix("command: quatuor ").and_then(shlex::split).or_fail(|| format!("invalid command {line}"))?;
            let args = words.iter().map(String::as_str).collect::<Vec<_>>();
            let output = Self::call(&binary, &args, temp.path())?;
            let status = output.status.code().or_fail(|| format!("{line} was interrupted"))?;
            let mut bytes = format!("{line}\nexit: {status}\n").into_bytes();
            if !output.stdout.is_empty() {
                bytes.extend_from_slice(b"stdout:\n");
                bytes.extend_from_slice(&output.stdout);
            }
            bytes.extend_from_slice(b"stderr:\n");
            bytes.extend_from_slice(&output.stderr);
            Self::compare(&bytes, expected.as_bytes(), line)?;
        }
        for (name, file) in [("target", models.target().to_owned()), ("draft", format!("{}/model.safetensors", models.draft().trim_end_matches('/')))] {
            Self::golden(workspace, &["inspect", &format!("--{name}"), &file], &fs::read(workspace.path(format!("tests/cli/v1/inspect/{name}.txt")))?)?;
        }
        writeln!(std::io::stdout(), "cli-parity: versions, help, errors and model metadata matched")?;
        if goldens_only {
            return Ok(());
        }
        let target = models.target();
        for args in [
            vec!["tokenize", "--target", target, "--special", "Été 🐈\n<|im_end|>"],
            vec!["tokenize", "--target", target, "--chat", "Rust et Metal"],
            vec!["check", "--target", target],
            vec!["reference", "--target", target, "--max-tokens", "2", "Hello"],
            vec![
                "agree",
                "--target",
                target,
                "--text",
                "tests/recordings/v1/inputs/paragraph-f.txt",
                "--tokens",
                "32",
                "--rows",
                "8",
                "--half-experts",
                "--half-dense",
            ],
        ] {
            let expected = Self::call(&workspace.path(ParityLiveCommand::REFERENCE_BINARY), &args, &workspace.path("."))?;
            let actual = Self::call(&binary, &args, &workspace.path("."))?;
            CheckError::require(
                expected.status.success() && actual.status.success(),
                format!("{} failed: {} {}", args[0], String::from_utf8_lossy(&actual.stderr), String::from_utf8_lossy(&expected.stderr)),
            )?;
            Self::compare(&actual.stdout, &expected.stdout, args[0])?;
            writeln!(std::io::stdout(), "cli-parity: {} stdout matched V1 ({} bytes)", args[0], actual.stdout.len())?;
        }
        Ok(())
    }
}
