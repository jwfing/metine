import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models/mlx-community__Qwen3.8-27B-4bit"
DST = ROOT / "models/qwen3.8-27b-m5w"


def tensors(files):
    out = {}
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        data = np.memmap(f, dtype=np.uint8, mode="r", offset=8 + n)
        for k, v in h.items():
            if k != "__metadata__":
                b, e = v["data_offsets"]
                out[k] = (v["dtype"], v["shape"], data[b:e], b)
    return out, n


src, _ = tensors(sorted(SRC.glob("model-*.safetensors")))
dst, header_len = tensors([DST / "model.m5w"])
cfg = json.load(open(SRC / "config.json"))["text_config"]
m = "language_model.model."
expect = {"embed": [m + "embed_tokens"], "lm_head": ["language_model.lm_head"]}
copies = {"final_norm": m + "norm.weight"}
for i in range(cfg["num_hidden_layers"]):
    p, q = f"{m}layers.{i}.", f"l{i}."
    copies[q + "in_norm"] = p + "input_layernorm.weight"
    copies[q + "post_norm"] = p + "post_attention_layernorm.weight"
    expect[q + "gate_up"] = [p + "mlp.gate_proj", p + "mlp.up_proj"]
    expect[q + "down"] = [p + "mlp.down_proj"]
    if (i + 1) % cfg["full_attention_interval"]:
        a = p + "linear_attn."
        expect[q + "lin_in"] = [a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"]
        expect[q + "lin_out"] = [a + "out_proj"]
        copies.update({q + "conv": a + "conv1d.weight", q + "a_log": a + "A_log", q + "dt_bias": a + "dt_bias",
                       q + "gnorm": a + "norm.weight"})
    else:
        a = p + "self_attn."
        expect[q + "attn_in"] = [a + "q_proj", a + "k_proj", a + "v_proj"]
        expect[q + "attn_out"] = [a + "o_proj"]
        copies.update({q + "q_norm": a + "q_norm.weight", q + "k_norm": a + "k_norm.weight"})

bad = 0
names = set(copies) | {k + s for k in expect for s in (".weight", ".sb")}
if set(dst) != names:
    print("FAIL tensor names differ:", sorted(set(dst) ^ names)[:5])
    bad += 1
for d, s in copies.items():
    if dst[d][0] != src[s][0] or dst[d][1] != src[s][1] or not np.array_equal(dst[d][2], src[s][2]):
        print("FAIL copy", d)
        bad += 1
for d, parts in expect.items():
    w = np.concatenate([np.asarray(src[p + ".weight"][2]) for p in parts])
    sc = np.concatenate([np.asarray(src[p + ".scales"][2]).view(np.uint16).reshape(src[p + ".scales"][1]) for p in parts])
    bi = np.concatenate([np.asarray(src[p + ".biases"][2]).view(np.uint16).reshape(src[p + ".biases"][1]) for p in parts])
    sb = np.stack([sc, bi], axis=-1).reshape(sc.shape[0], -1)
    rows = sum(src[p + ".weight"][1][0] for p in parts)
    ok = (dst[d + ".weight"][1] == [rows, src[parts[0] + ".weight"][1][1]] and np.array_equal(dst[d + ".weight"][2], w)
          and dst[d + ".sb"][1] == list(sb.shape) and np.array_equal(np.asarray(dst[d + ".sb"][2]).view(np.uint16).reshape(sb.shape), sb))
    if not ok:
        print("FAIL fused", d)
        bad += 1
offsets_aligned = (8 + header_len) % 256 == 0 and all(dst[k][3] % 16 == 0 for k in dst)
if not offsets_aligned:
    print("FAIL alignment")
    bad += 1
print(f"{'OK  ' if bad == 0 else 'FAIL'} {len(dst)} tensors: {len(copies)} copies, {len(expect)} fused quantized matrices "
      f"byte-identical to source; data start {8 + header_len} bytes")
sys.exit(0 if bad == 0 else 1)
