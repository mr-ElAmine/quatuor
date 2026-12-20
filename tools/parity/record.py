"""Records the reference scenarios with a quatuor binary, one process at a time.

    python3 -I record.py --binary <quatuor> --target <target> --draft <draft> --out <folder> [scenario ...]

Each scenario runs once, in a fresh process, and writes <folder>/<scenario>.jsonl; the process
outputs go to --logs (they may name the model folders: keep them out of a recordings folder). The server
scenario also writes <folder>/g-serve-4-slots.answers.json: each request and its answer,
without the answer's id, creation time and timings. Before each run, the script waits until
no other quatuor process runs. The inputs come from tests/recordings/v1/inputs/.
"""

import argparse
import json
import os
import re
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

INPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "recordings", "v1", "inputs")
PROMPT = "Write a Rust function that parses one CSV line into fields, with quoted fields and escaped quotes."
PORT = 18088
U1 = "Write a Python function that checks whether a number is prime."
U2 = "Write a Go function that reverses the words of a sentence."
U3 = "Now add a docstring and type hints to that function."

# The arguments of each scenario; the text, when there is one, comes last, after --record.
SCENARIOS = {
    "a-run-draft": (["run", "--target", "<target>", "--draft", "<draft>", "--chat", "--max-tokens", "160"], PROMPT),
    "b-run-draft-exact": (["run", "--target", "<target>", "--draft", "<draft>", "--chat", "--max-tokens", "160", "--exact"], PROMPT),
    "c-run-nodraft": (["run", "--target", "<target>", "--chat", "--max-tokens", "48"], PROMPT),
    "d-bench-8-draft": (["bench", "--target", "<target>", "--draft", "<draft>", "--streams", "8", "--tokens", "32", "--journal", "/dev/null"], None),
    "e-bench-16-draft": (["bench", "--target", "<target>", "--draft", "<draft>", "--streams", "16", "--tokens", "32", "--journal", "/dev/null"], None),
    "f-run-long-draft": (["run", "--target", "<target>", "--draft", "<draft>", "--chat", "--max-tokens", "48", "--context", "5120"], "<prompt-f>"),
    "g-serve-4-slots": (["serve", "--target", "<target>", "--draft", "<draft>", "--slots", "4", "--port", str(PORT)], None),
}


def wait_for_the_gpu():
    """Waits while another quatuor process runs: the model takes about 15 GB."""
    while subprocess.run(["pgrep", "-x", "quatuor"], capture_output=True).returncode == 0:
        print("a quatuor process runs: waiting", file=sys.stderr, flush=True)
        time.sleep(20)


def post(body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def chat(messages):
    return {"messages": messages, "max_tokens": 64, "stream": False}


def serve(command, log):
    """Starts the server, sends A, B, A again and C one at a time, then stops it by its PID."""
    system = open(os.path.join(INPUTS, "system-g.txt")).read()
    # A server already on the port would answer in place of the one being recorded.
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} is in use: stop the server that listens there")
    process = subprocess.Popen(command, stdout=log, stderr=log)
    answers = []
    try:
        deadline = time.time() + 900
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"the server ended with {process.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(2)
        a = chat([{"role": "system", "content": system}, {"role": "user", "content": U1}])
        b = chat([{"role": "system", "content": system}, {"role": "user", "content": U2}])
        for name, body in [("A", a), ("B", b), ("A again", a)]:
            answers.append({"request": name, "body": body, "answer": post(body)})
        first = answers[0]["answer"]["choices"][0]["message"]["content"]
        c = chat([{"role": "system", "content": system}, {"role": "user", "content": U1}, {"role": "assistant", "content": first}, {"role": "user", "content": U3}])
        answers.append({"request": "C (A's next turn)", "body": c, "answer": post(c)})
    finally:
        process.terminate()
        process.wait(timeout=120)
    for item in answers:
        for key in ("id", "created"):
            item["answer"].pop(key, None)
        item["answer"]["usage"].pop("timings", None)
    return answers


def checked_stdout(scenario, data):
    """Only elapsed times and throughput vary between two runs of a bench scenario."""
    if scenario[0] not in ("d", "e"):
        return data
    metrics = (
        rb"(: +)\d+\.\d( tok/s in all, +)\d+\.\d( per stream;)",
        rb"(per cycle: draft )\d+\.\d( ms, verify )\d+\.\d( ms \(GPU )\d+\.\d(, inputs )\d+\.\d(\), commit )\d+\.\d( ms)",
    )
    for metric in metrics:
        match = re.search(metric, data)
        if not match:
            raise ValueError(f"{scenario}: unexpected benchmark output: {data!r}")
        data = data[:match.start()] + b"#".join(x.strip(b" ") for x in match.groups()) + data[match.end():]
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--check-stdout", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--logs", default=None, help="folder of the process outputs (default: a new temporary folder)")
    parser.add_argument("scenarios", nargs="*")
    args = parser.parse_args()
    values = {"<target>": args.target, "<draft>": args.draft}
    os.makedirs(args.out, exist_ok=True)
    logs = args.logs or tempfile.mkdtemp(prefix="quatuor-record-")
    os.makedirs(logs, exist_ok=True)
    for name in args.scenarios or list(SCENARIOS):
        wait_for_the_gpu()
        options, text = SCENARIOS[name]
        record = os.path.join(args.out, f"{name}.jsonl")
        command = [args.binary, *[values.get(a, a) for a in options], "--record", record]
        if text == "<prompt-f>":
            text = open(os.path.join(INPUTS, "prompt-f.txt")).read()
        begun = time.time()
        with open(os.path.join(logs, f"{name}.log"), "w") as log:
            if name.startswith("g-"):
                answers = serve(command, log)
                with open(os.path.join(args.out, f"{name}.answers.json"), "w") as out:
                    json.dump(answers, out, indent=1, ensure_ascii=False)
                code = 0
            else:
                process = subprocess.run(command + ([text] if text else []), stdout=subprocess.PIPE, stderr=log, check=True)
                code = process.returncode
                output = f"{name[0]}.stdout"
                (Path(logs) / output).write_bytes(process.stdout)
                if args.check_stdout:
                    expected = (Path(INPUTS).parent / "answers" / output).read_bytes()
                    if checked_stdout(name, process.stdout) != checked_stdout(name, expected):
                        raise ValueError(f"{name}: stdout differs from V1, see {logs}/{output}")
        print(f"{name}: exit {code}, {time.time() - begun:.0f} s, {os.path.getsize(record)} bytes, log {logs}/{name}.log", flush=True)


main()
