# Every cache and build product stays inside the project folder.
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
export CARGO_HOME := $(ROOT).cache/cargo
export CARGO_TARGET_DIR := $(ROOT)build
CARGO := cargo

.PHONY: build release test check fmt lab clean
build:
	$(CARGO) build
release:
	$(CARGO) build --release
test:
	$(CARGO) test --release
check:
	$(CARGO) fmt --check
	$(CARGO) clippy --release --all-targets -- -D warnings
	$(CARGO) test --release
fmt:
	$(CARGO) fmt
clean:
	rm -rf build
