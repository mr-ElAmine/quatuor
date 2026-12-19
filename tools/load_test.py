"""Send concurrent chat requests to a local `quatuor serve` and report their speed.

Standard library only. Each request streams; the script measures, per request, the time to
the first text and the decoding speed, then the total throughput of the run.

Usage: python3 tools/load_test.py [--url URL] [--concurrency N] [--requests N] [--max-tokens N]
                                  [--shared FILE ...] [--shared-bytes N]
                                  [--context FILE ...] [--context-bytes N] [--turns 1|2]
                                  [--sample] [--journal FILE --label TEXT]

The micro-task of an agent: with --shared, every request starts with the same system message
(the first bytes of the files, a system prompt and tool descriptions, say); with --context,
each request's user message starts with the first bytes of one of the files, in turn (the
code the agent works on), then its task. With --turns 2, each agent then sends a second
request that extends its conversation with the first answer and a follow-up.

With --sample, a thread reads every second the GPU utilization (ioreg), the server's memory
footprint (footprint), the swap in use (sysctl) and, on a laptop, the power the system draws
(the battery's SystemLoad, in mW); the report gives their mean and peak, and the gigabytes
swapped out during the run (vm_stat).
"""
import argparse
import json
import re
import statistics
import subprocess
import threading
import time
import urllib.request

TASKS = [
    "Write a Python function that removes duplicate lines from a file while keeping their order.",
    "Write a Rust function that parses a CSV line with quoted fields, then explain it briefly.",
    "Write a TypeScript function that debounces another function, with a short example.",
    "Write a SQL query that returns the ten customers with the highest total order amount.",
    "Write a Bash script that finds the five largest files under a folder.",
    "Write a Go function that reverses a singly linked list, with a test.",
    "Explain the difference between a process and a thread in five sentences.",
    "Write a C function that checks whether a string is a palindrome, ignoring case.",
]

FOLLOW_UP = "Now list two edge cases your answer does not handle, in one sentence each."


def request(url, messages, max_tokens):
    """Streams one chat completion; returns its times, text and usage."""
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "stream": True}).encode()
    started = time.perf_counter()
    first = None
    usage = None
    text = []
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            delta = chunk["choices"][0]["delta"] if chunk.get("choices") else {}
            if delta.get("content"):
                text.append(delta["content"])
                if first is None:
                    first = time.perf_counter() - started
            if chunk.get("usage"):
                usage = chunk["usage"]
    return {"seconds": time.perf_counter() - started, "first": first, "text": "".join(text), "usage": usage or {}}


def read_start(paths, size):
    parts = []
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            parts.append(f.read(size))
    return parts


def swapouts():
    """Bytes swapped out since boot."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = re.search(r"page size of (\d+) bytes", out)
    count = re.search(r"Swapouts:\s+(\d+)", out)
    return int(page.group(1)) * int(count.group(1)) if page and count else None


class Sampler(threading.Thread):
    """Reads the GPU utilization, the server's footprint, the swap in use and the system's
    power every second."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.samples = []
        self.done = threading.Event()

    @staticmethod
    def command(args):
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def run(self):
        while not self.done.is_set():
            gpu = re.search(r'"Device Utilization %"=(\d+)', self.command(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"]))
            swap = re.search(r"used = ([\d.]+)M", self.command(["sysctl", "-n", "vm.swapusage"]))
            load = re.search(r'"SystemLoad"=(\d+)', self.command(["ioreg", "-rn", "AppleSmartBattery"]))
            footprint = None
            if self.pid:
                found = re.search(r"Footprint:\s+([\d.]+) (KB|MB|GB)", self.command(["footprint", str(self.pid)]))
                if found:
                    footprint = float(found.group(1)) * {"KB": 1e-6, "MB": 1e-3, "GB": 1.0}[found.group(2)]
            self.samples.append({
                "gpu_percent": int(gpu.group(1)) if gpu else None,
                "swap_gigabytes": float(swap.group(1)) / 1024 if swap else None,
                "footprint_gigabytes": footprint,
                "system_watts": int(load.group(1)) / 1000 if load else None,
            })
            self.done.wait(1.0)

    def summary(self):
        out = {}
        for key in ("gpu_percent", "swap_gigabytes", "footprint_gigabytes", "system_watts"):
            values = [s[key] for s in self.samples if s[key] is not None]
            if values:
                out[key] = {"mean": round(statistics.fmean(values), 2), "max": round(max(values), 2)}
        return out


def server_pid():
    # The process name, not the command line: a shell that started the server matches that.
    found = subprocess.run(["pgrep", "-x", "quatuor"], capture_output=True, text=True).stdout.split()
    return int(found[0]) if found else None


def quantiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {}
    at = lambda q: values[round((len(values) - 1) * q)]
    return {"p50": round(at(0.5), 2), "p95": round(at(0.95), 2), "max": round(values[-1], 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8088/v1/chat/completions")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=0, help="agents in all; defaults to the concurrency")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--shared", nargs="*", default=[], help="files whose start makes the system message of every request")
    parser.add_argument("--shared-bytes", type=int, default=6000, help="bytes taken from each shared file")
    parser.add_argument("--context", nargs="*", default=[], help="files whose start precedes the tasks, in turn")
    parser.add_argument("--context-bytes", type=int, default=5000, help="bytes taken from each context file")
    parser.add_argument("--turns", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sample", action="store_true", help="sample the GPU, the server's footprint and the swap")
    parser.add_argument("--journal", help="append the results to this JSON lines file")
    parser.add_argument("--label", default="", help="a name for the run in the journal")
    args = parser.parse_args()
    shared = "\n\n".join(read_start(args.shared, args.shared_bytes))
    contexts = read_start(args.context, args.context_bytes)
    count = args.requests or args.concurrency
    results = [[] for _ in range(count)]
    sampler = Sampler(server_pid()) if args.sample else None
    swapped = swapouts() if sampler else None
    if sampler:
        sampler.start()
    started = time.perf_counter()
    gate = threading.Semaphore(args.concurrency)

    def run(index):
        with gate:
            task = TASKS[index % len(TASKS)]
            if contexts:
                task = f"{contexts[index % len(contexts)]}\n\nAbout the text above: {task}"
            messages = ([{"role": "system", "content": shared}] if shared else []) + [{"role": "user", "content": task}]
            for turn in range(args.turns):
                if turn:
                    messages += [{"role": "assistant", "content": results[index][-1]["text"]}, {"role": "user", "content": FOLLOW_UP}]
                results[index].append(request(args.url, messages, args.max_tokens))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    if sampler:
        sampler.done.set()
        sampler.join()
    report = {"label": args.label, "unix_time": int(time.time()), "agents": count, "concurrency": args.concurrency,
              "max_tokens": args.max_tokens, "turns": args.turns, "wall_seconds": round(wall, 2), "per_turn": []}
    for turn in range(args.turns):
        rows = [r[turn] for r in results]
        for i, r in enumerate(rows):
            usage = r["usage"]
            timings = usage.get("timings", {})
            print(
                f"turn {turn + 1} request {i}: {usage.get('prompt_tokens', 0)} prompt tokens, {usage.get('completion_tokens', 0)} tokens, "
                f"first text {r['first'] or 0:.2f} s, {timings.get('tokens_per_second', 0):.1f} tok/s while writing, "
                f"queued {timings.get('queued', 0):.2f} s, total {r['seconds']:.2f} s"
            )
        prompt = sum(r["usage"].get("prompt_tokens", 0) for r in rows)
        completion = sum(r["usage"].get("completion_tokens", 0) for r in rows)
        report["per_turn"].append({
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "first_text_seconds": quantiles([r["first"] for r in rows]),
            "total_seconds": quantiles([r["seconds"] for r in rows]),
            "writing_tokens_per_second": quantiles([r["usage"].get("timings", {}).get("tokens_per_second") for r in rows]),
        })
    completion = sum(t["completion_tokens"] for t in report["per_turn"])
    prompt = sum(t["prompt_tokens"] for t in report["per_turn"])
    report["completion_tokens_per_second"] = round(completion / wall, 1)
    report["prompt_tokens"] = prompt
    if sampler:
        report["system"] = sampler.summary()
        end = swapouts()
        if swapped is not None and end is not None:
            report["system"]["swapped_out_gigabytes"] = round((end - swapped) / 1e9, 3)
    print(f"{count} agents, {args.concurrency} at once, {args.turns} turn(s): {prompt} prompt tokens, {completion} tokens "
          f"in {wall:.2f} s, {completion / wall:.1f} tok/s in all")
    for turn, t in enumerate(report["per_turn"]):
        print(f"turn {turn + 1}: first text {t['first_text_seconds']}, total {t['total_seconds']}, "
              f"writing tok/s {t['writing_tokens_per_second']}")
    if sampler:
        print(f"system: {report['system']}")
    if args.journal:
        with open(args.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps({"experiment": "load", "result": report}) + "\n")


if __name__ == "__main__":
    main()
