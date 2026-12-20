"""Writes the offsets at which V1's dispatches bind each weight arena.

    python3 -I weight_binds.py <folder> <out>

Reads <folder>/*.jsonl, V1's recordings (FORMAT.md), and writes <out>, the file
tests/recordings/v1/weight-binds.json: for each weight arena, named by its byte length, the
sorted distinct byte offsets that a dispatch binds it at, over every recording. The target's
arenas are the three lengths of FORMAT.md ("Buffer ids"). The lengths of the draft's arenas
were read once in the recordings, and ARENAS holds them: its codes and scales are the buffers
that the `column_*` dispatches bind at indexes 0 and 1 beside the target's, and its vectors the
buffer that `draft_norm` binds at index 1.
The file names no tensor: the unit test of the weights service checks its layout against it,
so the file must not come from that code. Fails when a length names two buffers of a recording,
or no buffer of any recording.
"""

import argparse
import glob
import json
import os

# The target's codes, scales and vectors, then the draft's.
ARENAS = (9836216320, 218103808, 7204864, 360226816, 256, 431104)


def offsets(path):
    """The offsets bound on each arena of the recording at `path`, by arena length."""
    found = {length: set() for length in ARENAS}
    buffers = {}
    with open(path, "rb") as lines:
        for line in lines:
            if b'"event":"dispatch"' not in line:
                continue
            for _index, length, offset, buffer in json.loads(line)["buffers"]:
                if length in found:
                    assert buffers.setdefault(length, buffer) == buffer, f"{path}: two buffers of {length} bytes"
                    found[length].add(offset)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("out")
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(args.folder, "*.jsonl")))
    assert paths, f"no recording in {args.folder}"
    merged = {length: set() for length in ARENAS}
    for path in paths:
        for length, bound in offsets(path).items():
            merged[length] |= bound
    for length, bound in merged.items():
        assert bound, f"no recording binds an arena of {length} bytes"
    lines = [f'  "{length}": {json.dumps(sorted(merged[length]))}' for length in ARENAS]
    with open(args.out, "w") as out:
        out.write("{\n" + ",\n".join(lines) + "\n}\n")
    for length in ARENAS:
        print(f"{length}: {len(merged[length])} offsets")


if __name__ == "__main__":
    main()
