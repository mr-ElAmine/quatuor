"""Checks that the buffer ids change nothing else in the recordings.

    python3 -I strip.py <folder> <previous> [scenario ...]

For each scenario (default: every <previous>/*.jsonl), removes the 4th element, the buffer id,
of every binding of <folder>/<scenario>.jsonl and compares the result byte for byte with
<previous>/<scenario>.jsonl, recorded before the bindings had ids. Compares
<folder>/g-serve-4-slots.answers.json with the file of the same name in <previous> byte for
byte too. Every line of <folder> must be in canonical form. Exits with 1 if a file differs.
"""

import argparse
import hashlib
import json
import os
import sys

ANSWERS = "g-serve-4-slots.answers.json"


def canonical(event):
    return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def strip(path):
    """The recording at `path` without its buffer ids, and the count of bindings."""
    out = []
    bindings = 0
    with open(path, "rb") as lines:
        for line in lines:
            text = line.decode()
            event = json.loads(text)
            assert canonical(event) + "\n" == text, f"{path}: not canonical: {text[:120]}"
            if event["event"] == "dispatch":
                for binding in event["buffers"]:
                    assert len(binding) == 4, f"{path}: a binding is not [index, length, offset, id]: {binding}"
                    del binding[3]
                    bindings += 1
                text = canonical(event) + "\n"
            out.append(text.encode())
    return b"".join(out), bindings


def first_difference(a, b):
    """The 1-based number of the first line that differs between `a` and `b`."""
    for number, (x, y) in enumerate(zip(a.split(b"\n"), b.split(b"\n")), 1):
        if x != y:
            return number
    return min(a.count(b"\n"), b.count(b"\n")) + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("previous")
    parser.add_argument("scenarios", nargs="*")
    args = parser.parse_args()
    names = args.scenarios or sorted(f[: -len(".jsonl")] for f in os.listdir(args.previous) if f.endswith(".jsonl"))
    failed = False
    for name in names:
        stripped, bindings = strip(os.path.join(args.folder, f"{name}.jsonl"))
        previous = open(os.path.join(args.previous, f"{name}.jsonl"), "rb").read()
        same = stripped == previous
        failed |= not same
        lines = stripped.count(b"\n")
        print(
            f"{name}: {bindings} bindings stripped, {lines} lines, sha256 {hashlib.sha256(stripped).hexdigest()}, "
            + ("identical to the previous recording" if same else f"DIFFERS from the previous recording from line {first_difference(stripped, previous)}")
        )
    if ANSWERS[: -len(".answers.json")] in names:
        same = open(os.path.join(args.folder, ANSWERS), "rb").read() == open(os.path.join(args.previous, ANSWERS), "rb").read()
        failed |= not same
        print(f"{ANSWERS}: " + ("identical to the previous answers" if same else "DIFFERS from the previous answers"))
    sys.exit(1 if failed else 0)


main()
