use serde::Deserialize;

/// `xtask/tools.toml`: the pinned toolchain and tool binaries.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsFile {
    toolchain: ToolchainVersions,
    tools: ToolVersions,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct ToolchainVersions {
    rustc: String,
    cargo: String,
    clippy: String,
    rustfmt: String,
    clang_format: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct ToolVersions {
    ast_grep: String,
    cargo_deny: String,
    cargo_shear: String,
    jscpd: String,
}

impl ToolsFile {
    pub const PATH: &str = "xtask/tools.toml";

    /// Each toolchain component: its name, the command that prints its version, and the pinned version.
    pub fn toolchain(&self) -> [(&str, &'static [&'static str], &str); 5] {
        let pins = &self.toolchain;
        [
            ("rustc", &["rustc", "-V"], pins.rustc.as_str()),
            ("cargo", &["cargo", "-V"], pins.cargo.as_str()),
            ("clippy", &["cargo", "clippy", "-V"], pins.clippy.as_str()),
            ("rustfmt", &["rustfmt", "-V"], pins.rustfmt.as_str()),
            ("clang-format", &["xcrun", "clang-format", "--version"], pins.clang_format.as_str()),
        ]
    }

    /// Each binary of `.cache/tools/bin`, with its pinned version.
    pub fn tools(&self) -> [(&str, &str); 4] {
        let pins = &self.tools;
        [
            ("ast-grep", pins.ast_grep.as_str()),
            ("cargo-deny", pins.cargo_deny.as_str()),
            ("cargo-shear", pins.cargo_shear.as_str()),
            ("jscpd", pins.jscpd.as_str()),
        ]
    }
}
