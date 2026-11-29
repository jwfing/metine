import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = [("ttft", "time_to_first_token", "TTFT ms"), ("itl", "inter_token_latency", "ITL ms"),
           ("lat", "request_latency", "latency s"), ("osl", "usage_completion_tokens", "OSL")]


def trial(path):
    d = json.loads(path.read_text())
    if d.get("error_summary"):
        raise SystemExit(f"{path}: errors {d['error_summary']}")
    out = {k: d[key]["avg"] for k, key, _ in METRICS}
    out["isl"] = d["usage_prompt_tokens"]["avg"]
    out["n"] = d["request_count"]["avg"]
    return out


def fmt(xs, scale=1.0, digits=0):
    m = statistics.mean(xs) * scale
    s = statistics.stdev(xs) * scale if len(xs) > 1 else 0.0
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def main():
    model = sys.argv[1]
    base = Path(sys.argv[2]) / model if len(sys.argv) > 2 else ROOT / ".tmp/aiperf" / model
    rows = []
    for engine_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for cell in sorted((p for p in engine_dir.iterdir() if p.is_dir()), key=lambda p: int(p.name.split("x")[0])):
            ts = [trial(f) for f in sorted(cell.glob("t*/profile_export_aiperf.json"))]
            if not ts:
                continue
            ttft = [t["ttft"] for t in ts]
            decode = [1000.0 / t["itl"] for t in ts]
            prefill = [t["isl"] / (t["ttft"] / 1000.0) for t in ts]
            rows.append((cell.name, engine_dir.name, len(ts), int(sum(t["n"] for t in ts)), fmt([t["isl"] for t in ts]),
                         fmt([t["osl"] for t in ts]), fmt(ttft, 1e-3, 2), fmt(prefill), fmt(decode, digits=1),
                         fmt([t["lat"] for t in ts], 1e-3, 1)))
    print(f"| ISL x OSL | engine | trials | requests | ISL (server) | OSL (server) | TTFT s | prefill tok/s | decode tok/s | request latency s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: (int(r[0].split("x")[0]), r[1])):
        print("| " + " | ".join(str(x) for x in r) + " |")


main()
