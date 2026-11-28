import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METINE = ROOT / "build/metine"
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


def metine_bench(model, np, ng, qwen):
    out = run([METINE, "bench", "-m", model, "-p", str(np + 1 if qwen else np), "-n", str(ng)])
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
ap.add_argument("--llama", action="store_true", help="rerun llama-bench instead of using the T0.9 numbers")
args = ap.parse_args()
results = {}
for name, mtw, gguf in MODELS:
    qwen = name.startswith("qwen")
    r = metine_bench(mtw, 512, 128, qwen)
    r["pp2048"] = metine_bench(mtw, 2048, 16, qwen)["pp2048"]
    if name == "qwen 4-bit (MLX)":
        out = run([METINE, "run", "-m", mtw, "-p", CODE, "--temp", "0", "--no-think", "-n", "256", "--spec", "7"])
        if "mtp speculative" not in out:
            raise SystemExit("FAIL: the code-prompt run did not use mtp speculative decoding")
        r["tg_spec_code"] = need(r"decode \d+ tokens ([0-9.]+) tok/s", out, "decode rate")
    if name == "inkling":
        out = run([METINE, "run", "-m", mtw, "-p", CODE, "--temp", "0", "-n", "256", "--dspark", DSPARK, "--spec", "2"])
        if "dspark speculative" not in out:
            raise SystemExit("FAIL: the code-prompt run did not use dspark speculative decoding")
        r["tg_spec_code"] = need(r"decode \d+ tokens ([0-9.]+) tok/s", out, "decode rate")
    results[name] = {"metine": r, "llama.cpp": llama(gguf) if args.llama else BASELINE[name]}
    print(name, json.dumps(results[name]), flush=True)

previous = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else None
commit = run(["git", "rev-parse", "--short", "HEAD"]).strip()
lines = [f"# 回归基准（T7.4）", "", f"提交 {commit}，{time.strftime('%Y-%m-%d %H:%M')}，`python bench/regression.py{' --llama' if args.llama else ''}`。"
         f"llama.cpp 列{'为本次重跑 llama-bench（-fa 1 -r 2）' if args.llama else '取 T0.9 实测（bench/baseline.md）'}。", "",
         "| 模型 | 指标 | metine | llama.cpp | MLX | 相对最快现有实现 | 上次 metine | 变化 |", "|---|---|---|---|---|---|---|---|"]
regressions = []
for name, r in results.items():
    for key in ["pp512", "pp2048", "tg128", "tg_spec_code", "bandwidth", "overhead"]:
        if key not in r["metine"]:
            continue
        v = r["metine"][key]
        ref = key if key != "tg_spec_code" else "tg128"
        base = r["llama.cpp"].get(ref)
        mlx = MLX.get(name, {}).get(ref)
        best = max([x for x in (base, mlx) if x] or [0])
        prev = previous[name]["metine"].get(key) if previous and name in previous else None
        change = ""
        if prev is not None:
            d = (v - prev) / prev * 100 if prev else 0.0
            change = f"{v - prev:+.2f} 个百分点" if key == "overhead" else f"{d:+.1f}%"
            worse = d < -5 if key != "overhead" else v - prev > 1.0
            if worse:
                regressions.append(f"{name} {key}: {prev} -> {v}")
                change += " 回归"
        rate = key not in ("bandwidth", "overhead")
        ratio = f"{v / best:.2f}" if best and rate else ""
        unit = " GB/s" if key == "bandwidth" else "%" if key == "overhead" else " tok/s"
        lines.append(f"| {name} | {key} | {v:.2f}{unit} | {f'{base:.2f}' if base and rate else ''} | {f'{mlx:.2f}' if mlx and rate else ''} | {ratio} | "
                     f"{'' if prev is None else f'{prev:.2f}'} | {change} |")
lines += ["", "llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（metine 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。",
          "MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。",
          "Qwen 的 `metine bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。",
          "tg_spec_code：qwen 行为 `metine run --temp 0 --no-think -n 256 --spec 7`，代码类提示，MTP 推测解码（T10.7 起草稿长度按置信度自适应、最多 7；T10.6 为固定 4，之前为 2；日志须显示 mtp speculative）；inkling 行为 `metine run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2`（默认思考强度，日志须显示 dspark speculative）。都相对逐 token 解码的最快现有实现。",
          "qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。",
          "inkling 的 pp 是批量预填充（块长 2048；块长 > 4 时专家、> 16 时稠密投影用 `matmul2d`，fp16 激活，见 docs/inkling.md；参数与调参见 docs/chips.md）。",
          "回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。"]
if regressions:
    lines += ["", "本次回归：" + "；".join(regressions)]
OUT_MD.write_text("\n".join(lines) + "\n")
OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
print("\n".join(lines))
sys.exit(1 if regressions else 0)
