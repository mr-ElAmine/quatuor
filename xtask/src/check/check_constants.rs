/// Where the pinned tool binaries live, from the workspace root.
pub const TOOLS_DIRECTORY: &str = ".cache/tools/bin";

/// The V1 code still waiting to move (§14): some checks tolerate it until S17.
pub const LEGACY_DIRECTORY: &str = "src/legacy/";

/// The application sources.
pub const SOURCE_DIRECTORY: &str = "src/";

/// The cargo target directory, shared with the Makefile.
pub const BUILD_DIRECTORY: &str = "build";

pub const AST_GREP: &str = "ast-grep";
pub const CARGO_DENY: &str = "cargo-deny";
pub const CARGO_SHEAR: &str = "cargo-shear";
pub const JSCPD: &str = "jscpd";
