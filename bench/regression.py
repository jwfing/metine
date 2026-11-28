import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINF = ROOT / "build/minf"
LLAMA = ROOT / "third_party/llama.cpp/build/bin/llama-bench"
OUT_MD, OUT_JSON = ROOT / "bench/regression.md", ROOT / "bench/regression.json"
MODELS = [("qwen 4-bit (MLX)", "models/qwen3.8-27b-mtw", "models/lmstudio-community__Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf"),
          ("qwen IQ3_S", "models/qwen3.8-27b-iq3s-mtw", "models/ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"),
          ("inkling", "models/inkling-2-mini-mtw", "models/ggml-org__Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf")]
MLX = {"qwen 4-bit (MLX)": {"pp512": 391.6, "pp2048": 411.2, "tg128": 18.36}}
BASELINE = {"qwen 4-bit (MLX)": {"pp512": 308.91, "pp2048": 306.92, "tg128": 16.06},
            "qwen IQ3_S": {"pp512": 317.10, "pp2048": 304.91, "tg128": 18.15},
            "inkling": {"pp512": 435.26, "pp2048": 372.62, "tg128": 35.33}}
DSPARK = "models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf"
CODE = "Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests."


def run(cmd):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-3000:])
        raise SystemExit(f"FAIL: {' '.join(map(str, cmd))} exited {p.returncode}")
    return p.stdout + p.stderr


def need(pattern, text, what):
    m = re.search(pattern, text, re.M)
    if not m:
        raise SystemExit(f"FAIL: no {what} in the output:\n{text[-2000:]}")
    return float(m.group(1))


def minf_bench(model, np, ng, qwen):
    out = run([MINF, "bench", "-m", model, "-p", str(np + 1 if qwen else np), "-n", str(ng)])
    return {f"pp{np}": need(rf"^pp{np}\t([0-9.]+)", out, f"pp{np}"), f"tg{ng}": need(rf"^tg{ng}\t([0-9.]+)", out, f"tg{ng}"),
            "bandwidth": need(r"^bandwidth\t([0-9.]+) GB/s", out, "bandwidth"), "overhead": need(r"^submit_sync_overhead\t(-?[0-9.]+)%", out, "overhead")}


def llama(gguf):
    out = run([LLAMA, "-m", gguf, "-p", "512,2048", "-n", "128", "-fa", "1", "-r", "2", "-o", "json"])
    rows = json.loads(out[out.index("["):out.rindex("]") + 1])
    r = {}
    for row in rows:
        key = f"pp{row['n_prompt']}" if row["n_gen"] == 0 else f"tg{row['n_gen']}"
        r[key] = row["avg_ts"]
    return r


ap = argparse.ArgumentParser()
ap.add_argument("--llama", action="store_true", help="rerun llama-bench instead of using the baseline numbers")
args = ap.parse_args()
results = {}
for name, mtw, gguf in MODELS:
    qwen = name.startswith("qwen")
    r = minf_bench(mtw, 512, 128, qwen)
    r["pp2048"] = minf_bench(mtw, 2048, 16, qwen)["pp2048"]
    if name == "qwen 4-bit (MLX)":
        out = run([MINF, "run", "-m", mtw, "-p", CODE, "--temp", "0", "--no-think", "-n", "256", "--spec", "7"])
        if "mtp speculative" not in out:
            raise SystemExit("FAIL: the code-prompt run did not use mtp speculative decoding")
        r["tg_spec_code"] = need(r"decode \d+ tokens ([0-9.]+) tok/s", out, "decode rate")
    if name == "inkling":
        out = run([MINF, "run", "-m", mtw, "-p", CODE, "--temp", "0", "-n", "256", "--dspark", DSPARK, "--spec", "2"])
        if "dspark speculative" not in out:
            raise SystemExit("FAIL: the code-prompt run did not use dspark speculative decoding")
        r["tg_spec_code"] = need(r"decode \d+ tokens ([0-9.]+) tok/s", out, "decode rate")
    results[name] = {"minf": r, "llama.cpp": llama(gguf) if args.llama else BASELINE[name]}
    print(name, json.dumps(results[name]), flush=True)

previous = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else None
commit = run(["git", "rev-parse", "--short", "HEAD"]).strip()
lines = [f"# Regression benchmark", "", f"Commit {commit}, {time.strftime('%Y-%m-%d %H:%M')}, `python bench/regression.py{' --llama' if args.llama else ''}`. "
         f"llama.cpp column: {'llama-bench rerun in this run (-fa 1 -r 2)' if args.llama else 'baseline measurement in docs/performance.md'}.", "",
         "| Model | Metric | minf | llama.cpp | MLX | vs fastest existing | Previous minf | Change |", "|---|---|---|---|---|---|---|---|"]
regressions = []
for name, r in results.items():
    for key in ["pp512", "pp2048", "tg128", "tg_spec_code", "bandwidth", "overhead"]:
        if key not in r["minf"]:
            continue
        v = r["minf"][key]
        ref = key if key != "tg_spec_code" else "tg128"
        base = r["llama.cpp"].get(ref)
        mlx = MLX.get(name, {}).get(ref)
        best = max([x for x in (base, mlx) if x] or [0])
        prev = previous[name]["minf"].get(key) if previous and name in previous else None
        change = ""
        if prev is not None:
            d = (v - prev) / prev * 100 if prev else 0.0
            change = f"{v - prev:+.2f} pp" if key == "overhead" else f"{d:+.1f}%"
            worse = d < -5 if key != "overhead" else v - prev > 1.0
            if worse:
                regressions.append(f"{name} {key}: {prev} -> {v}")
                change += " REGRESSION"
        rate = key not in ("bandwidth", "overhead")
        ratio = f"{v / best:.2f}" if best and rate else ""
        unit = " GB/s" if key == "bandwidth" else "%" if key == "overhead" else " tok/s"
        lines.append(f"| {name} | {key} | {v:.2f}{unit} | {f'{base:.2f}' if base and rate else ''} | {f'{mlx:.2f}' if mlx and rate else ''} | {ratio} | "
                     f"{'' if prev is None else f'{prev:.2f}'} | {change} |")
lines += ["", "llama.cpp files: qwen 4-bit rows use lmstudio Q4_K_M (minf reads the MLX 4-bit weights), qwen IQ3_S rows use the same ISTA IQ3_S file, inkling rows use ggml-org IQ4_NL.",
          "The MLX column is the maximum over all trials of two baseline sessions (docs/performance.md); this script does not rerun MLX. mlx-lm does not support Inkling. \"vs fastest existing\" divides by the larger of llama.cpp and MLX.",
          "For Qwen, `minf bench` prefills N − 1 tokens and decodes the last one; the script passes N + 1, so pp512 / pp2048 are exactly 512 / 2048 tokens.",
          "tg_spec_code: the qwen row is `minf run --temp 0 --no-think -n 256 --spec 7` on a code prompt with MTP speculative decoding (confidence-adaptive draft length, at most 7; the log must show mtp speculative). The inkling row is `minf run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2` (default effort; the log must show dspark speculative). Both are compared with the fastest existing token-by-token decode.",
          "qwen IQ3_S pp processes the prompt token by token: batched prefill exists only for MLX 4-bit weights; the GGUF path has decode kernels only.",
          "inkling pp is batched prefill (chunk 2048; experts use `matmul2d` above 4 rows and dense projections above 16 rows, fp16 activations; see docs/inkling.md, and docs/chips.md for parameters and tuning).",
          "Regression rule: throughput more than 5% below the previous run, or submit overhead more than 1 percentage point higher."]
if regressions:
    lines += ["", "Regressions in this run: " + "; ".join(regressions)]
OUT_MD.write_text("\n".join(lines) + "\n")
OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
print("\n".join(lines))
sys.exit(1 if regressions else 0)
