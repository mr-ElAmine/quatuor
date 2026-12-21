# Every cache and build product stays inside the project folder.
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
export CARGO_HOME := $(ROOT).cache/cargo
export CARGO_TARGET_DIR := $(ROOT)build
# The pinned tool binaries (ast-grep, cargo-deny, cargo-shear, jscpd) come first.
export PATH := $(ROOT).cache/tools/bin:$(PATH)
CARGO := cargo

.PHONY: build release serve bench client load test-tools test check fmt audit live manifests parity-live cli-parity http-parity logits bench-ab kernels-ir clean
build:
	$(CARGO) build
release:
	$(CARGO) build --release
serve: release
	$(CARGO) xtask serve $(ARGS)
bench: release
	$(CARGO) xtask bench $(ARGS)
client:
	$(CARGO) xtask client $(ARGS)
load: release
	$(CARGO) xtask load --together --agent-ids --rewind $(ARGS)
test-tools: release
	$(CARGO) xtask test-tools $(ARGS)
test:
	$(CARGO) test --workspace --release
check:
	$(CARGO) xtask check
# The Rust sources, then the Metal sources with Xcode's clang-format (.clang-format).
fmt:
	$(CARGO) fmt --all
	xcrun clang-format -i $(wildcard kernels/*/*.metal kernels/*/*.h)
audit:
	$(CARGO) deny --workspace check advisories
# Every #[ignore] test, on the real GPU and the real models, on one test thread; refused while a quatuor process runs.
live:
	$(CARGO) xtask live
# The manifests of tests/model/ (tensor names, types and dims, the metadata the services read), from the models of
# local.toml; the manifest mocks read them.
manifests:
	$(CARGO) xtask manifests
# G2: the scenarios with --record on the release binary, compared with V1's recordings.
# SCENARIOS names a few of them (default: all seven). The paths of the models come from local.toml.
parity-live: release
	$(CARGO) xtask parity-live $(SCENARIOS)
cli-parity: release
	$(CARGO) xtask cli-parity
http-parity: release
	$(CARGO) xtask http-parity
# G3: lab top --dump on the three V1 texts, default and --float-dense, compared with V1's sha256.
logits: release
	$(CARGO) xtask logits
# G6: bench with V1's binary and the release binary in turn, AB then BA, each run on a calm machine; ARGS=--quick for
# the quick form; --control puts V1's binary on both sides.
# The paths of the models come from local.toml.
bench-ab: release
	$(CARGO) xtask bench-ab $(ARGS)
# G7: the normalized IR of every kernel, compared with the V1 reference (built once into .cache/v1-ir).
kernels-ir:
	$(CARGO) xtask kernels-ir
clean:
	rm -rf build
