import json
import random
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "build/sampler_dump"


def reference(c):
    x = np.array(c["logits"], dtype=np.float32).astype(np.float64)
    for i in set(c["seen"]):
        if c["repeat"] != 1.0:
            x[i] = x[i] / c["repeat"] if x[i] > 0 else x[i] * c["repeat"]
        x[i] -= c["presence"]
    order = np.argsort(-x, kind="stable")
    if c["temperature"] == 0:
        return [int(order[0])], [1.0]
    k = c["top_k"] if c["top_k"] > 0 else len(x)
    order = order[:k]
    p = np.exp((x[order] - x[order[0]]) / c["temperature"])
    p /= p.sum()
    keep = min(int(np.searchsorted(np.cumsum(p), c["top_p"]) + 1), len(p)) if c["top_p"] < 1.0 else len(p)
    keep = max(1, int(np.sum(p[:keep] >= c["min_p"] * p[0])))
    q = p[:keep] / p[:keep].sum()
    return [int(i) for i in order[:keep]], [float(v) for v in q]


def mlx_kept(logits, kind, value):
    lp = mx.array(np.array(logits, dtype=np.float32))
    lp = lp - mx.logsumexp(lp)
    out = {"top_k": lambda: apply_top_k(lp[None], value), "top_p": lambda: apply_top_p(lp[None], value),
           "min_p": lambda: apply_min_p(lp[None], value)}[kind]()
    return set(int(i) for i in np.nonzero(np.isfinite(np.array(out[0])))[0])


rng = random.Random(3)
cases = []
for i in range(300):
    n = rng.choice([5, 50, 1000, 248320])
    logits = [rng.gauss(0, rng.choice([0.5, 2, 6])) for _ in range(n)]
    cases.append({
        "logits": logits, "seen": [rng.randrange(n) for _ in range(rng.choice([0, 3, 40]))],
        "temperature": rng.choice([0.0, 0.3, 0.7, 1.0, 1.5]), "top_k": rng.choice([0, 1, 20, 100]),
        "top_p": rng.choice([1.0, 0.95, 0.8, 0.3]), "min_p": rng.choice([0.0, 0.05, 0.2]),
        "presence": rng.choice([0.0, 1.5]), "repeat": rng.choice([1.0, 1.1, 0.9]),
        "u": [rng.random() for _ in range(5)],
    })
out = subprocess.run([str(DUMP)], input=json.dumps({"cases": cases}).encode(), capture_output=True, check=True)
results = [json.loads(line) for line in out.stdout.decode().split("\n") if line]
bad = 0
for c, r in zip(cases, results):
    ids, p = reference(c)
    if r["ids"] != ids or not np.allclose(r["p"], p, rtol=1e-5, atol=1e-7):
        bad += 1
        if bad <= 3:
            print("FAIL distribution", {k: c[k] for k in c if k not in ("logits", "seen", "u")}, len(ids), len(r["ids"]))
        continue
    if "full" in r:
        full = {int(k): v for k, v in r["full"].items()}
        if sorted(full) != sorted(ids) or not np.allclose([full[i] for i in ids], p, rtol=1e-4, atol=1e-7):
            bad += 1
            print("FAIL full distribution", {k: c[k] for k in c if k not in ("logits", "seen", "u")}, len(ids), len(full))
            continue
    cum = np.cumsum(p)
    want = [ids[min(int(np.searchsorted(cum, u, side="right")), len(ids) - 1)] for u in c["u"]]
    if r["picks"] != want:
        bad += 1
        print("FAIL pick", r["picks"], want)
for i in range(60):
    n = 1000
    logits = [rng.gauss(0, 3) for _ in range(n)]
    kind, value = rng.choice([("top_k", rng.choice([1, 5, 20])), ("top_p", rng.choice([0.3, 0.8, 0.95])),
                              ("min_p", rng.choice([0.05, 0.2]))])
    c = {"logits": logits, "seen": [], "temperature": 1.0, "top_k": value if kind == "top_k" else 0,
         "top_p": value if kind == "top_p" else 1.0, "min_p": value if kind == "min_p" else 0.0,
         "presence": 0.0, "repeat": 1.0, "u": []}
    r = json.loads(subprocess.run([str(DUMP)], input=json.dumps({"cases": [c]}).encode(), capture_output=True,
                                  check=True).stdout.decode())
    if set(r["ids"]) != mlx_kept(logits, kind, value):
        bad += 1
        print("FAIL vs mlx-lm", kind, value, len(r["ids"]), len(mlx_kept(logits, kind, value)))
print(f"{'OK  ' if bad == 0 else 'FAIL'} {len(cases)} pipeline cases vs numpy reference (HF/vLLM order), "
      f"60 single-filter cases at temperature 1 vs mlx-lm filter semantics, {bad} failures")
sys.exit(0 if bad == 0 else 1)
