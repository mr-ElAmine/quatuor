"""Check the frozen CLI output and compare the model diagnostics with a pristine V1 binary."""

import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

CORPUS = Path("tests/cli/v1")


def run(binary, command, cwd=None):
    return subprocess.run([binary, *command], cwd=cwd, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)


def require(actual, expected, name):
    if actual != expected:
        first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
        raise ValueError(f"{name} differs at byte {first}: {actual[first:first+100]!r} vs {expected[first:first+100]!r}")


def check_version(binary, expected):
    for option in ("--version", "-V"):
        result = run(binary, [option])
        result.check_returncode()
        require(result.stdout, f"quatuor {expected}\n".encode(), option)
        require(result.stderr, b"", option)
    print(f"cli-parity: both version flags report {expected}", flush=True)


def goldens(binary, target, draft):
    for path in sorted((CORPUS / "help").glob("*.txt")):
        command = [] if path.stem == "quatuor" else path.stem.split("-")
        result = run(binary, [*command, "--help"])
        result.check_returncode()
        require(result.stdout, path.read_bytes(), path)
        require(result.stderr, b"", path)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder / "target").symlink_to(target.resolve(), target_is_directory=True)
        (folder / "tests").symlink_to(Path("tests").resolve(), target_is_directory=True)
        for path in sorted((CORPUS / "errors").glob("*.txt")):
            expected = path.read_bytes()
            line = expected.splitlines()[0]
            args = shlex.split(line.decode())
            if args[:2] != ["command:", "quatuor"]:
                raise ValueError(f"Unexpected command in {path}")
            result = run(binary, args[2:], folder)
            report = line + b"\nexit: %d\n" % result.returncode
            if result.stdout:
                report += b"stdout:\n" + result.stdout
            require(report + b"stderr:\n" + result.stderr, expected, path)
    for name, location in (("target", target), ("draft", draft / "model.safetensors")):
        result = run(binary, ["inspect", "--" + name, location])
        result.check_returncode()
        require(result.stderr, b"", name)
        require(result.stdout, (CORPUS / "inspect" / (name + ".txt")).read_bytes(), name)
    print("cli-parity: all help, errors and model metadata matched V1", flush=True)


def diagnostics(args):
    target = ["--target", args.target]
    commands = [
        ["tokenize", *target, "--special", "Été 🐈\n<|im_end|>"],
        ["tokenize", *target, "--chat", "Rust et Metal"],
        ["check", *target],
        ["reference", *target, "--max-tokens", "2", "Hello"],
        ["agree", *target, "--text", "tests/recordings/v1/inputs/paragraph-f.txt",
         "--tokens", "32", "--rows", "8", "--half-experts", "--half-dense"],
    ]
    for command in commands:
        expected = run(args.reference, command)
        expected.check_returncode()
        result = run(args.binary, command)
        result.check_returncode()
        require(result.stdout, expected.stdout, command[0])
        print(f"cli-parity: {command[0]} stdout matched V1 ({len(result.stdout)} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    for flag in ("reference", "binary", "target", "draft"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--expected-version", required=True)
    args = parser.parse_args()
    check_version(args.binary.resolve(), args.expected_version)
    goldens(args.binary.resolve(), args.target, args.draft)
    diagnostics(args)


if __name__ == "__main__":
    main()
