# Every cache and build product stays inside the project folder.
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
export CARGO_HOME := $(ROOT).cache/cargo
export CARGO_TARGET_DIR := $(ROOT)build
# The pinned tool binaries (ast-grep, cargo-deny, cargo-shear, jscpd) come first.
export PATH := $(ROOT).cache/tools/bin:$(PATH)
CARGO := cargo

.PHONY: build release test check fmt audit clean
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
clean:
	rm -rf build
