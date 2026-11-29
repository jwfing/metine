import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/minf"
DRAFT = ROOT / "models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf"
PORT = 18082
LOG = ROOT / ".tmp/check_serve_dspark.log"
LOG_PLAIN = ROOT / ".tmp/check_serve_plain.log"
PROMPTS = ["Write a Python function that merges two sorted lists, with a short docstring.", "用三段话介绍上海的历史。"]
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name} {detail}")


def ask(prompt, **kw):
    body = dict({"model": "inkling", "messages": [{"role": "user", "content": prompt}], "max_tokens": 200, "reasoning_effort": "low"}, **kw)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        m = json.loads(r.read())["choices"][0]
    return m["message"].get("reasoning_content", "") + "|" + (m["message"]["content"] or ""), m["finish_reason"]


def server(extra, path):
    path.parent.mkdir(exist_ok=True)
    log = open(path, "w")
    p = subprocess.Popen([str(MINF), "serve", "--models", "inkling=models/inkling-2-mini-mtw", "--port", str(PORT), "--ctx", "8192"] + extra, cwd=ROOT,
                         stderr=log, stdout=log)
    for _ in range(240):
        if "listening" in path.read_text() or p.poll() is not None:
            break
        time.sleep(0.5)
    if p.poll() is not None:
        raise SystemExit("FAIL: server exited\n" + path.read_text()[-2000:])
    return p


srv = server(["--dspark", str(DRAFT)], LOG)
try:
    spec = {}
    for p in PROMPTS:
        spec[p], fin = ask(p, temperature=0)
        again = ask(p, temperature=0)[0]
        check(f"greedy with dspark, prompt-cache hit gives the same reply {p[:24]!r}", again == spec[p] and fin in ("stop", "length"))
    a, fin = ask(PROMPTS[0], temperature=1.0, seed=7)
    b = ask(PROMPTS[0], temperature=1.0, seed=7)[0]
    c = ask(PROMPTS[0], temperature=1.0, seed=8)[0]
    check("sampling with dspark: same seed gives the same reply (cache hit), another seed differs", a == b and a != c and fin in ("stop", "length"))
    a = ask(PROMPTS[1], temperature=0.6, top_p=0.95, presence_penalty=1.0, seed=3)[0]
    check("sampling with dspark, top_p and presence penalty", len(a) > 20)
    hits = [int(x) for x in re.findall(r"prompt \d+ tokens \((\d+) cached\)", LOG.read_text())]
    check("repeated prompts restore target and draft state from the prompt cache", sum(h > 0 for h in hits) >= 3, f"cached tokens per request {hits}")
    rates = [float(x) for x in re.findall(r"dspark \d+ rounds, ([0-9.]+) tokens per round", LOG.read_text())]
    check("dspark accepts drafts", rates and max(rates) > 1.2, f"tokens per round {rates}")
finally:
    srv.terminate()
    srv.wait()
srv = server([], LOG_PLAIN)
try:
    for p in PROMPTS:
        plain = ask(p, temperature=0)[0]
        n = next((i for i in range(min(len(plain), len(spec[p]))) if plain[i] != spec[p][i]), None)
        check(f"greedy with dspark equals greedy without {p[:24]!r}", plain == spec[p], "" if plain == spec[p] else f"first difference at char {n}")
finally:
    srv.terminate()
    srv.wait()
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
