"""Replay the captured wire requests serially on two fresh local servers."""

import argparse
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


def serve(label, binary, target, draft, cases):
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    with socket.socket() as check:
        if check.connect_ex(ADDRESS) == 0:
            raise RuntimeError(f"Port {ADDRESS[1]} is already taken")
    if subprocess.run(["pgrep", "-x", "quatuor"], stdout=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("Another quatuor process is running")
    command = [binary, "serve", "--target", target, "--draft", draft, "--slots", "4", "--port", str(ADDRESS[1])]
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
            for case in cases:
                name = case["case"]
                (folder / (name + ".response")).write_bytes(play(request(case)))
                print(label, name, flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=120)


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
    args = parser.parse_args()
    cases = json.loads((CORPUS / "corpus.json").read_text())["order"]
    for label, binary in (("v1", args.reference), ("current", args.binary)):
        serve(label, binary, args.target, args.draft, cases)
    compare(cases, [OUT / "v1", OUT / "current"])


if __name__ == "__main__":
    main()
