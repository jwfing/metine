import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/minf"
DRAFT = ROOT / "models/qwen3.8-27b-dspine-mtw"
PORT = 18083
LOG = ROOT / ".tmp/check_serve_dspine.log"
LOG_PLAIN = ROOT / ".tmp/check_serve_dspine_plain.log"
PROMPTS = ["Write a Python function that merges two sorted lists, with a short docstring.", "用三段话介绍上海的历史。"]
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name} {detail}")


def ask(prompt, **kw):
    body = dict({"model": "qwen", "messages": [{"role": "user", "content": prompt}], "max_tokens": 200, "reasoning_effort": "none"}, **kw)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        m = json.loads(r.read())["choices"][0]
    return m["message"].get("reasoning_content", "") + "|" + (m["message"]["content"] or ""), m["finish_reason"]


def server(extra, path):
    path.parent.mkdir(exist_ok=True)
    log = open(path, "w")
    p = subprocess.Popen([str(MINF), "serve", "--models", "qwen=models/qwen3.8-27b-mtw", "--port", str(PORT), "--ctx", "8192"] + extra, cwd=ROOT,
                         stderr=log, stdout=log)
    for _ in range(240):
        if "listening" in path.read_text() or p.poll() is not None:
            break
        time.sleep(0.5)
    if p.poll() is not None:
        raise SystemExit("FAIL: server exited\n" + path.read_text()[-2000:])
    return p


GREEDY = [dict(temperature=0, presence_penalty=0), dict(temperature=0, presence_penalty=1.5)]
srv = server(["--dspine", str(DRAFT)], LOG)
try:
    spec = {}
    for p in PROMPTS:
        for g in GREEDY:
            spec[p, g["presence_penalty"]], fin = ask(p, **g)
            again = ask(p, **g)[0]
            check(f"greedy with dspine, presence {g['presence_penalty']}, prompt-cache hit gives the same reply {p[:24]!r}",
                  again == spec[p, g["presence_penalty"]] and fin in ("stop", "length"))
    a, fin = ask(PROMPTS[0], temperature=1.0, top_p=0.95, seed=7)
    b = ask(PROMPTS[0], temperature=1.0, top_p=0.95, seed=7)[0]
    c = ask(PROMPTS[0], temperature=1.0, top_p=0.95, seed=8)[0]
    check("sampling with dspine: same seed gives the same reply (cache hit), another seed differs", a == b and a != c and fin in ("stop", "length"))
    a = ask(PROMPTS[1], temperature=1.0, top_p=0.95, top_k=0, repetition_penalty=1.1, seed=3)[0]
    check("sampling with dspine, top_k 0, top_p and repetition penalty", len(a) > 20)
    text = LOG.read_text()
    hits = [int(x) for x in re.findall(r"prompt \d+ tokens \((\d+) cached\)", text)]
    check("repeated prompts restore target and draft state from the prompt cache", sum(h > 0 for h in hits) >= 5, f"cached tokens per request {hits}")
    rates = [float(x) for x in re.findall(r"dspine \d+ verify rounds, [0-9.]+ drafts verified and ([0-9.]+) tokens emitted per round", text)]
    check("dspine accepts drafts", rates and max(rates) > 3, f"tokens per round {rates}")
finally:
    srv.terminate()
    srv.wait()
srv = server([], LOG_PLAIN)
try:
    # The zh reply with presence 1.5 reaches a top-2 logit gap of 3e-4, which batched verify logits can flip.
    for p, g in [(PROMPTS[0], GREEDY[0]), (PROMPTS[0], GREEDY[1]), (PROMPTS[1], GREEDY[0])]:
        plain = ask(p, **g)[0]
        got = spec[p, g["presence_penalty"]]
        n = next((i for i in range(min(len(plain), len(got))) if plain[i] != got[i]), None)
        check(f"greedy with dspine equals greedy with mtp, presence {g['presence_penalty']} {p[:24]!r}", plain == got,
              "" if plain == got else f"first difference at char {n}")
finally:
    srv.terminate()
    srv.wait()
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
