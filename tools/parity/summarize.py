"""Checks and summarizes recordings: canonical form, cycles, hashes, tokens, kernels.

    python3 -I summarize.py <folder> [--second <folder>] [--trimmed] [--out <file>] [--source <text>]

Reads <folder>/*.jsonl and, for the server scenario, <folder>/g-serve-4-slots.answers.json.
With --second, compares each recording byte for byte with the file of the same name there
(a second run, in a fresh process). Writes <folder>/summary.json unless --out names a file.
With --trimmed, writes only the keys of TRIMMED and TRIMMED_CYCLE, on one line: the golden that
the GPU-free replay reads, tests/recordings/v1/summary.trimmed.json, written by
    python3 -I tools/parity/summarize.py .cache/recordings/v1 --trimmed --out tests/recordings/v1/summary.trimmed.json
Fails on a line that is not in canonical form, and on a binding whose buffer id is not
canonical: ids not numbered in the order of first binding, or an id bound with two lengths.
FORMAT.md describes the fields.
"""

import argparse
import collections
import hashlib
import json
import os

GPU_EVENTS = {"begin", "dispatch", "send", "commit", "wait"}
# The keys that --trimmed keeps, per scenario and per cycle. Per cycle, sha256 hashes every line of
# the segment in order and sha256_gpu its GPU lines: with the token lines, which the replay compares
# one by one, sha256 fixes the place of each token line among the GPU lines of its cycle.
TRIMMED = ["command", "file", "bytes", "lines", "preamble_lines", "cycles", "verify_cycles", "total_dispatches", "events", "command_buffers", "kernels", "buffer_lengths", "per_cycle"]
TRIMMED_CYCLE = ["cycle", "verify", "heads", "slots", "dispatches", "command_buffers", "sha256", "sha256_gpu"]
PROMPT = "Write a Rust function that parses one CSV line into fields, with quoted fields and escaped quotes."
COMMANDS = {
    "a-run-draft": f'quatuor run --target <target> --draft <draft> --chat --max-tokens 160 --record a-run-draft.jsonl "{PROMPT}"',
    "b-run-draft-exact": f'quatuor run --target <target> --draft <draft> --chat --max-tokens 160 --exact --record b-run-draft-exact.jsonl "{PROMPT}"',
    "c-run-nodraft": f'quatuor run --target <target> --chat --max-tokens 48 --record c-run-nodraft.jsonl "{PROMPT}"',
    "d-bench-8-draft": "quatuor bench --target <target> --draft <draft> --streams 8 --tokens 32 --journal /dev/null --record d-bench-8-draft.jsonl",
    "e-bench-16-draft": "quatuor bench --target <target> --draft <draft> --streams 16 --tokens 32 --journal /dev/null --record e-bench-16-draft.jsonl",
    "f-run-long-draft": 'quatuor run --target <target> --draft <draft> --chat --max-tokens 48 --context 5120 --record f-run-long-draft.jsonl "$(cat inputs/prompt-f.txt)"',
    "g-serve-4-slots": "quatuor serve --target <target> --draft <draft> --slots 4 --port 18088 --record g-serve-4-slots.jsonl"
    " ; then POST /v1/chat/completions, one request at a time, each after the previous answer:"
    " A, B, A again, C (bodies in requests; tools/record.py sends them)",
}


def canonical(event):
    return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def summarize(folder, name, second):
    data = open(os.path.join(folder, f"{name}.jsonl"), "rb").read()
    lines = data.decode().split("\n")
    assert lines[-1] == "", f"{name}: the file ends with a newline"
    lines = lines[:-1]
    segments = [[]]
    kernels = collections.Counter()
    # The length of each buffer, by id: an id is the count of buffers bound before it.
    lengths = []
    events = collections.Counter()
    per_slot = collections.defaultdict(list)
    streams = []
    open_streams = {}
    last_verify = None
    for line in lines:
        event = json.loads(line)
        assert canonical(event) == line, f"{name}: not canonical: {line[:120]}"
        kind = event["event"]
        events[kind] += 1
        if kind == "cycle":
            segments.append([])
            last_verify = event["verify"]
        segments[-1].append(line)
        if kind == "dispatch":
            kernels[event["kernel"]] += 1
            for index, binding in enumerate(event["buffers"]):
                assert len(binding) == 4 and binding[0] == index, f"{name}: not a binding [index, length, offset, id]: {binding}"
                length, buffer = binding[1], binding[3]
                if buffer == len(lengths):
                    lengths.append(length)
                assert buffer < len(lengths), f"{name}: buffer id {buffer} where the next new id is {len(lengths)}: {line[:120]}"
                assert lengths[buffer] == length, f"{name}: buffer id {buffer} has {lengths[buffer]} bytes, here {length}: {line[:120]}"
        if kind == "accept":
            slot = event["slot"]
            per_slot[slot].extend(event["tokens"])
            # With a draft, a token kept after a prompt read (a cycle that does not verify)
            # starts a new stream in the slot.
            if not last_verify or slot not in open_streams:
                open_streams[slot] = {"slot": slot, "tokens": []}
                streams.append(open_streams[slot])
            open_streams[slot]["tokens"].extend(event["tokens"])
    if events["accept"] and not any('"verify":true' in segment[0] for segment in segments[1:]):
        # Plain decoding (run without a draft): no cycle verifies, one stream per slot.
        streams = [{"slot": slot, "tokens": tokens} for slot, tokens in sorted(per_slot.items())]
    cycles = []
    for index, segment in enumerate(segments[1:], 1):
        head = json.loads(segment[0])
        text = "".join(line + "\n" for line in segment)
        gpu = "".join(line + "\n" for line in segment if json.loads(line)["event"] in GPU_EVENTS)
        cycles.append(
            {
                "cycle": index,
                "verify": head["verify"],
                "heads": head["heads"],
                "slots": [[s["slot"], s["pos"], len(s["tokens"])] for s in head["slots"]],
                "dispatches": sum(1 for line in segment if '"event":"dispatch"' in line),
                "command_buffers": sum(1 for line in segment if '"event":"begin"' in line),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "sha256_gpu": hashlib.sha256(gpu.encode()).hexdigest(),
            }
        )
    summary = {
        "command": COMMANDS.get(name, ""),
        "file": f"{name}.jsonl",
        "bytes": len(data),
        "lines": len(lines),
        "sha256": hashlib.sha256(data).hexdigest(),
        "preamble_lines": len(segments[0]),
        "cycles": len(cycles),
        "verify_cycles": sum(1 for c in cycles if c["verify"]),
        "dispatches_per_cycle": [c["dispatches"] for c in cycles],
        "total_dispatches": events["dispatch"],
        "events": dict(sorted(events.items())),
        "command_buffers": {"main": data.count(b'"queue":"main"'), "side": data.count(b'"queue":"side"')},
        "kernels": dict(sorted(kernels.items())),
        "buffer_lengths": lengths,
        "tokens_per_slot": {str(slot): tokens for slot, tokens in sorted(per_slot.items())},
        "streams": streams,
        "per_cycle": cycles,
    }
    if second:
        other = open(os.path.join(second, f"{name}.jsonl"), "rb").read()
        summary["determinism"] = {
            "runs": 2,
            "identical": other == data,
            "note": "recorded twice, each in a fresh process; the second file compared byte for byte",
        }
    answers = os.path.join(folder, f"{name}.answers.json")
    if os.path.exists(answers):
        summary["requests"] = [
            {
                "request": item["request"],
                "body": item["body"],
                "content": item["answer"]["choices"][0]["message"]["content"],
                "finish_reason": item["answer"]["choices"][0]["finish_reason"],
                "usage": {k: v for k, v in item["answer"]["usage"].items() if k != "timings"},
            }
            for item in json.load(open(answers))
        ]
    return summary


def trim(summary):
    kept = {key: summary[key] for key in TRIMMED}
    kept["per_cycle"] = [{key: cycle[key] for key in TRIMMED_CYCLE} for cycle in summary["per_cycle"]]
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--second", default=None)
    parser.add_argument("--trimmed", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--source", default="V1 reference plus recorder.patch")
    args = parser.parse_args()
    names = sorted(f[: -len(".jsonl")] for f in os.listdir(args.folder) if f.endswith(".jsonl"))
    result = {
        "format": "FORMAT.md",
        "source": args.source,
        "machine": "Apple M2 Pro, 19-core GPU, 32 GB",
        "models": {"<target>": "Qwen4-35B-A3B UD-IQ1_M GGUF (2 shards)", "<draft>": "incoai/Qwen4-35B-A3B-DFlash2 (safetensors)"},
        "scenarios": {name: summarize(args.folder, name, args.second) for name in names},
    }
    if args.trimmed:
        result["scenarios"] = {name: trim(s) for name, s in result["scenarios"].items()}
    with open(args.out or os.path.join(args.folder, "summary.trimmed.json" if args.trimmed else "summary.json"), "w") as out:
        if args.trimmed:
            out.write(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        else:
            json.dump(result, out, indent=1, ensure_ascii=False)
        out.write("\n")
    for name, s in result["scenarios"].items():
        same = s.get("determinism", {}).get("identical")
        print(
            f"{name}: {s['bytes']} bytes, {s['lines']} lines, {s['cycles']} cycles ({s['verify_cycles']} verify), "
            f"{s['total_dispatches']} dispatches, {len(s['kernels'])} kernels, {len(s['buffer_lengths'])} buffers, "
            f"side command buffers {s['command_buffers']['side']}"
            + ("" if same is None else f", second run identical: {same}")
        )


main()
