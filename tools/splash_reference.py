#!/usr/bin/env python3
"""Collect reference outputs from a running Splash server, for the tests of quatuor.

Splash must serve the same GGUF on 127.0.0.1 with `--verify-rows all`, so a greedy request
that runs alone repeats. Usage: splash_reference.py PORT OUTPUT.json
"""
import json
import sys
import urllib.request

PORT = int(sys.argv[1])
OUTPUT = sys.argv[2]

TEXTS = [
    "Hello world!",
    "L'été dernier, j'ai écrit 12345 lignes de code.",
    "fn main() {\n    println!(\"ok\");\n}\n",
    "def f(x):\n\treturn x  *  2\n\n\n# done",
    "    indented\n        more\n",
    "don't I'LL we've THEY'RE",
    "3.14159 + 2,718 = 5.86",
    "日本語のテキストと中文",
    "emoji 🎉🚀 and ümlaut",
    "e\u0301cole",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
    "<think>reasoning</think>answer",
    "   leading spaces and trailing   ",
    "\n\n\nnewlines\r\n\r\nwindows",
    "https://example.com/path?q=1&r=two#frag",
    "a" * 40,
    "SELECT * FROM users WHERE id = 42;",
    "    return self._cache.get(key, default)",
    "x=[1,2,3];y={'a':1}",
    "Ünïcödé ñ ç ß Ω",
]

CHATS = [
    {"messages": [{"role": "user", "content": "Bonjour"}], "reasoning_effort": "off"},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}], "reasoning_effort": "high"},
    {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "bye"}],
     "reasoning_effort": "low"},
]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n",
    "Voici une liste de trois fruits :",
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWrite a Python function that reverses a string.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "1, 2, 3, 4, 5,",
]


def post(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def main():
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=60) as response:
        model = json.load(response)["data"][0]["id"]
    out = {"tokenize": [], "templates": [], "greedy": []}
    for text in TEXTS:
        out["tokenize"].append({"text": text, "tokens": post("/tokenize", {"content": text, "add_special": False})["tokens"]})
    for chat in CHATS:
        rendered = post("/apply-template", {**chat, "add_generation_prompt": True})
        out["templates"].append({**chat, "rendered": rendered})
    for prompt in PROMPTS:
        response = post("/v1/completions", {"model": model, "prompt": prompt, "max_tokens": 40, "temperature": 0,
                                            "stream": False})
        out["greedy"].append({"prompt": prompt, "text": response["choices"][0]["text"], "usage": response.get("usage")})
        print(json.dumps(out["greedy"][-1], ensure_ascii=False)[:200], flush=True)
    with open(OUTPUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


main()
