"""Replay the captured wire requests serially on two fresh local servers."""

import argparse
from contextlib import contextmanager
from statistics import median
import sys
import tempfile
import json
from pathlib import Path
import re
import socket
import subprocess
import time

CORPUS = Path("tests/http/v1")
ADDRESS = ("127.0.0.1", 18088)
OUT = Path(".cache/http-parity")


def request(case):
    name = case["case"]
    if "request_head_file" not in case:
        return (CORPUS / (name + ".request")).read_bytes()
    prefix, suffix = case["body_prefix"].encode(), b'"}]}'
    size = case["body_length"] - len(prefix) - len(suffix)
    return (CORPUS / case["request_head_file"]).read_bytes() + prefix + b"a" * size + suffix


def play(data):
    with socket.create_connection(ADDRESS, timeout=600) as connection:
        connection.sendall(data)
        return b"".join(iter(lambda: connection.recv(65536), b""))


def masked(data):
    data = re.sub(rb'"created":\d+', b'"created":0', data)
    data = re.sub(rb'"id":"chatcmpl-[0-9a-f]+"', b'"id":"chatcmpl-X"', data)
    return re.sub(rb'"timings":\{[^}]*\}', b'"timings":{}', data)


def normalize(data, head_only=False):
    """Check all lengths before masking, then recompute only the lengths that depend on masked fields."""
    head, body = data.split(b"\r\n\r\n", 1)
    headers = []
    for line in head.split(b"\r\n"):
        if line.startswith(b"Date: "):
            line = b"Date: <date>"
        if not head_only and line.startswith(b"Content-Length: "):
            if line != b"Content-Length: %d" % len(body):
                raise ValueError(f"Incorrect content length in {head!r}")
            line = b"Content-Length: %d" % len(masked(body))
        headers.append(line)
    if b"Transfer-Encoding: chunked" not in headers:
        return headers, [masked(body)]
    chunks = []
    while body != b"0\r\n\r\n":
        raw_size, body = body.split(b"\r\n", 1)
        size = int(raw_size, 16)
        if not size or raw_size != b"%x" % size or body[size:size + 2] != b"\r\n":
            raise ValueError("Invalid chunk framing")
        chunks.append(masked(body[:size]))
        body = body[size + 2:]
    return headers, chunks


@contextmanager
def server(folder, binary, target, draft, slots, *extra):
    folder.mkdir(parents=True, exist_ok=True)
    with socket.socket() as check:
        if check.connect_ex(ADDRESS) == 0:
            raise RuntimeError(f"Port {ADDRESS[1]} is already taken")
    if subprocess.run(["pgrep", "-x", "quatuor"], stdout=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("Another quatuor process is running")
    command = [binary, "serve", "--target", target, "--draft", draft, "--slots", str(slots), "--port", str(ADDRESS[1]), *extra]
    with (folder / "server.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            until = time.monotonic() + 600
            while process.poll() is None and time.monotonic() < until:
                try:
                    with socket.create_connection(ADDRESS, timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"Server unavailable, see {log.name}")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=120)


def serve(label, binary, target, draft, cases):
    folder = OUT / label
    with server(folder, binary, target, draft, 4):
        for case in cases:
            name = case["case"]
            (folder / (name + ".response")).write_bytes(play(request(case)))
            print(label, name, flush=True)


def reference_inputs(folder):
    """Use one frozen corpus on both sides. E43's original source backups are unavailable."""
    names = [
        "cli/bench", "cli/lab", "cli/run", "engine/draft", "engine/mod", "engine/weights",
        "formats/gguf", "gpu/mod", "lab/column", "lab/linear", "lab/machine", "model/config",
        "reference/mod", "serve/api", "serve/scheduler", "text/tokenizer",
    ]
    revision = Path("tests/recordings/v1/REVISION").read_text().strip()
    system = "docs/recherche/web-qwen4-et-services.md"
    paths = []
    for path in [system, *("src/" + name + ".rs" for name in names)]:
        output = folder / path
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_bytes(subprocess.check_output(["git", "show", f"{revision}:{path}"]))
        paths.append(str(output))
    return ["--shared", paths[0], "--shared-bytes", "7800", "--context", *paths[1:], "--context-bytes", "4900"]


def load_sample(folder, args, binary, inputs):
    journal = folder / "load.jsonl"
    url = f"http://{ADDRESS[0]}:{ADDRESS[1]}/v1/chat/completions"
    with server(folder, binary, args.target, args.draft, 16, "--context", "5120"):
        # E43 measures the sixteen clients after a run with eight on the same server.
        for clients in ("8", "16"):
            command = [sys.executable, "-I", "tools/load_test.py", "--url", url,
                       "--concurrency", clients, "--max-tokens", "300", "--journal", journal, *inputs]
            with (folder / (clients + ".log")).open("wb") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    result = json.loads(journal.read_text().splitlines()[-1])["result"]
    if result["agents"] != 16 or result["prompt_tokens"] <= 0 or result["per_turn"][0]["completion_tokens"] <= 0:
        raise ValueError(f"Incomplete load run in {folder}")
    return result


def compare_load(args):
    parent = Path("build/bench-ab")
    parent.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="load-", dir=parent))
    inputs = reference_inputs(folder)
    print(f"load: paired V1 corpus in {folder}, original E43 inputs unavailable", flush=True)
    by_side = {"v1": [], "current": []}
    sides = [("v1", args.reference), ("current", args.binary)]
    for index in range(3):
        for side, binary in (sides if index % 2 == 0 else sides[::-1]):
            result = load_sample(folder / f"{index}-{side}", args, binary, inputs)
            by_side[side].append(result)
            print(f"load: {side} {index+1}: {result['prompt_tokens']} prompt tokens, "
                  f"{result['per_turn'][0]['completion_tokens']} generated in {result['wall_seconds']} s", flush=True)
    if len({s["prompt_tokens"] for runs in by_side.values() for s in runs}) != 1:
        raise ValueError("The servers did not read the same number of prompt tokens")
    seconds = {side: median(row["wall_seconds"] for row in runs) for side, runs in by_side.items()}
    limit = 71.57 * 1.03
    ratio = seconds["current"] / seconds["v1"]
    summary = {"median_seconds": seconds, "limit_seconds": limit, "current_over_v1": ratio,
               "fits_time_budget": seconds["current"] <= limit, "within_three_percent_of_v1": ratio <= 1.03}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("load:", summary)
    if not summary["fits_time_budget"] or not summary["within_three_percent_of_v1"]:
        raise SystemExit("Load time exceeds the budget or V1 by more than 3%")


def compare(cases, folders):
    failed = []
    for case in cases:
        name = case["case"] + ".response"
        head_only = request(case).startswith(b"HEAD ")
        expected = normalize((CORPUS / name).read_bytes(), head_only)
        for folder in folders:
            if normalize((folder / name).read_bytes(), head_only) != expected:
                failed.append(str(folder / name))
    if failed:
        raise ValueError("HTTP transcripts differ: " + ", ".join(failed))
    print(f"http-parity: {len(cases)} wire responses matched V1")


def main():
    parser = argparse.ArgumentParser()
    for flag in ("reference", "binary", "target", "draft"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    if args.load:
        return compare_load(args)
    cases = json.loads((CORPUS / "corpus.json").read_text())["order"]
    for label, binary in (("v1", args.reference), ("current", args.binary)):
        serve(label, binary, args.target, args.draft, cases)
    compare(cases, [OUT / "v1", OUT / "current"])


if __name__ == "__main__":
    main()
