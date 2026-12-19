# Source this file to run cargo by hand with project-local caches:
#   . tools/env.sh && cargo build --release
QUATUOR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export CARGO_HOME="$QUATUOR_ROOT/.cache/cargo"
export CARGO_TARGET_DIR="$QUATUOR_ROOT/build"
