use std::io::Write;

use crate::check::check_constants::AST_GREP;
use crate::check::check_constants::CARGO_DENY;
use crate::check::check_constants::CARGO_SHEAR;
use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::CheckError;
use crate::check::check_interface::CheckInterface;
use crate::check::clang_format_check::ClangFormatCheck;
use crate::check::jscpd_check::JscpdCheck;
use crate::check::links_check::LinksCheck;
use crate::check::pins_check::PinsCheck;
use crate::check::ports_check::PortsCheck;
use crate::check::rule_scope_check::RuleScopeCheck;
use crate::check::structure_check::StructureCheck;
use crate::check::suppression_check::SuppressionCheck;
use crate::check::tool_check::ToolCheck;
use crate::check::tool_check::ToolProgram;
use crate::check::toolchain_check::ToolchainCheck;
use crate::check::wording_check::WordingCheck;
use crate::check::workspace_types::Workspace;

/// `cargo xtask check`: the steps of `make check` in the order documented in `docs/standards/espace-de-travail.md`, stopping at the first failure.
pub struct CheckCommand {
    workspace: Workspace,
}

impl CheckCommand {
    const FORMAT: ToolCheck = ToolCheck::new("cargo fmt", ToolProgram::Cargo, &["fmt", "--all", "--check"], "run `make fmt`.");

    const AST_GREP_TEST: ToolCheck =
        ToolCheck::new("ast-grep test", ToolProgram::Pinned(AST_GREP), &["test"], "make each rule pass its valid and invalid fixtures.");

    const AST_GREP_SCAN: ToolCheck = ToolCheck::new("ast-grep scan", ToolProgram::Pinned(AST_GREP), &["scan"], "apply the rule's note printed above.");

    const CLIPPY: ToolCheck = ToolCheck::new(
        "cargo clippy",
        ToolProgram::Cargo,
        &["clippy", "--workspace", "--all-targets", "--release", "--", "-D", "warnings"],
        "fix each diagnostic in the source.",
    );
    const DENY: ToolCheck = ToolCheck::new(
        "cargo deny",
        ToolProgram::Pinned(CARGO_DENY),
        &["--workspace", "check", "bans", "licenses", "sources"],
        "change the dependency, or give the duplicate a reasoned `skip` entry in deny.toml.",
    );

    const SHEAR: ToolCheck = ToolCheck::new("cargo shear", ToolProgram::Pinned(CARGO_SHEAR), &[], "remove the dependency that no code uses.");

    const TEST: ToolCheck = ToolCheck::new("cargo test", ToolProgram::Cargo, &["test", "--workspace", "--release"], "make the failing test pass.");

    pub fn new(workspace: Workspace) -> Self {
        Self { workspace }
    }

    pub fn run(&self) -> Result<(), CheckError> {
        let steps: [&dyn CheckInterface; 17] = [
            &ToolchainCheck,
            &SuppressionCheck,
            &WordingCheck,
            &Self::FORMAT,
            &PinsCheck,
            &StructureCheck,
            &PortsCheck,
            &RuleScopeCheck,
            &Self::AST_GREP_TEST,
            &Self::AST_GREP_SCAN,
            &Self::CLIPPY,
            &Self::DENY,
            &Self::SHEAR,
            &JscpdCheck,
            &ClangFormatCheck,
            &Self::TEST,
            &LinksCheck,
        ];
        let mut out = std::io::stdout();
        let total = steps.len();
        for (index, step) in steps.iter().enumerate() {
            writeln!(out, "check {}/{total}: {}", index + 1, step.name()).or_fail(|| String::from("cannot write to stdout"))?;
            let notes = match step.run(&self.workspace) {
                Ok(notes) => notes,
                Err(error) => return Err(error.in_step(step.name())),
            };
            for note in notes {
                writeln!(out, "  note: {note}").or_fail(|| String::from("cannot write to stdout"))?;
            }
        }
        writeln!(out, "check: all {total} steps passed").or_fail(|| String::from("cannot write to stdout"))
    }
}
