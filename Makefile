# Every cache and build product stays inside the project folder.
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
export CARGO_HOME := $(ROOT).cache/cargo
export CARGO_TARGET_DIR := $(ROOT)build
# The pinned tool binaries (ast-grep, cargo-deny, cargo-shear, jscpd) come first.
export PATH := $(ROOT).cache/tools/bin:$(PATH)
CARGO := cargo

.PHONY: build release test check fmt audit parity-live clean
build:
	$(CARGO) build
release:
	$(CARGO) build --release
test:
	$(CARGO) test --workspace --release
check:
	$(CARGO) xtask check
fmt:
	$(CARGO) fmt --all
audit:
	$(CARGO) deny --workspace check advisories
# G2: the scenarios with --record on the release binary, compared with V1's recordings.
# SCENARIOS names a few of them (default: all seven). The paths of the models come from local.toml.
parity-live: release
	$(CARGO) xtask parity-live $(SCENARIOS)
clean:
	rm -rf build
