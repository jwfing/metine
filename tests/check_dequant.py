import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
from gguf import GGUFReader
from gguf.quants import dequantize

DUMP = ROOT / "build/dequant_dump"
GGUF_FILES = [
    "ggml-org__Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf",
    "ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf",
    "ggml-org__Qwen3.8-27B-GGUF/dflash-Qwen3.8-27B-Q8_0.gguf",
    "unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf",
]
MLX_DIRS = ["mlx-community__Qwen3.8-27B-4bit", "mlx-community__Qwen3.8-27B-MTP-4bit"]


def run_dump(path, requests, width):
    stdin = "".join(f"{k} {n} {r}\n" for k, n, r in requests)
    out = subprocess.run([str(DUMP), str(path)], input=stdin.encode(), capture_output=True, check=True).stdout
    got = np.frombuffer(out, dtype=np.float32)
    if got.size != sum(width):
        raise SystemExit(f"FAIL {path}: got {got.size} floats, expected {sum(width)}")
    return np.split(got, np.cumsum(width)[:-1])


def sample_rows(n):
    return sorted({0, n // 2, n - 1})


def report(label, got, ref):
    diff = [float(np.max(np.abs(g - r))) if g.size else 0.0 for g, r in zip(got, ref)]
    exact = sum(int(np.array_equal(g.view(np.uint32), r.view(np.uint32))) for g, r in zip(got, ref))
    ok = exact == len(ref)
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {exact}/{len(ref)} rows bit-exact, max_abs_diff={max(diff):.3g}")
    return ok


def check_gguf(rel):
    path = ROOT / "models" / rel
    r = GGUFReader(str(path))
    reqs, refs, widths, types = [], [], [], set()
    for t in r.tensors:
        data = t.data.reshape(-1, t.data.shape[-1]) if t.data.ndim > 1 else t.data.reshape(1, -1)
        for row in sample_rows(data.shape[0]):
            reqs.append(("gguf", t.name, row))
            ref = dequantize(data[row], t.tensor_type).astype(np.float32).reshape(-1)
            refs.append(ref)
            widths.append(ref.size)
        types.add(t.tensor_type.name)
    got = run_dump(path, reqs, widths)
    return report(f"{path.name} ({', '.join(sorted(types))})", got, refs)


def check_mlx(rel):
    import mlx.core as mx

    path = ROOT / "models" / rel
    weight_map = json.load(open(path / "model.safetensors.index.json"))["weight_map"]
    shards = {s: mx.load(str(path / s)) for s in set(weight_map.values())}
    prefixes = sorted(k[: -len(".scales")] for k in weight_map if k.endswith(".scales"))
    reqs, refs, widths = [], [], []
    for p in prefixes:
        w, s, b = (shards[weight_map[p + suffix]][p + suffix] for suffix in (".weight", ".scales", ".biases"))
        for row in sample_rows(w.shape[0]):
            ref = mx.dequantize(w[row : row + 1], s[row : row + 1].astype(mx.float32), b[row : row + 1].astype(mx.float32),
                               group_size=64, bits=4)
            ref = np.array(ref.astype(mx.float32)).reshape(-1)
            reqs.append(("mlx", p, row))
            refs.append(ref)
            widths.append(ref.size)
    got = run_dump(path, reqs, widths)
    return report(f"{rel} ({len(prefixes)} quantized weights)", got, refs)


ok = True
for f in GGUF_FILES:
    ok &= check_gguf(f)
for d in MLX_DIRS:
    ok &= check_mlx(d)
sys.exit(0 if ok else 1)
