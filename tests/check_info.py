import json

import numpy as np
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
from gguf import GGUFReader

METINE = ROOT / "build/metine"


def metine_info(path):
    out = subprocess.run([str(METINE), "info", str(path)], check=True, capture_output=True, text=True).stdout
    tensors, meta = {}, {}
    for line in out.splitlines():
        f = line.split("\t")
        if f[0] == "tensor":
            tensors[f[1]] = (f[2], [int(x) for x in f[3].split(",")] if f[3] else [], int(f[4]), f[5])
        elif f[0] == "meta":
            meta[f[1]] = f[2:]
    return tensors, meta


TYPE_NAMES = {"UINT8": "u8", "INT8": "i8", "UINT16": "u16", "INT16": "i16", "UINT32": "u32", "INT32": "i32",
              "FLOAT32": "f32", "BOOL": "bool", "STRING": "str", "ARRAY": "arr", "UINT64": "u64", "INT64": "i64",
              "FLOAT64": "f64"}


def escape(s):
    return s.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def fmt_scalar(type_name, v):
    if type_name == "str":
        return escape(v if isinstance(v, str) else bytes(v).decode("utf-8"))
    if type_name == "f32":
        return float(np.float32(v))
    if type_name == "f64":
        return float(v)
    return str(int(v))


def ref_gguf(path):
    r = GGUFReader(str(path))
    tensors = {}
    for t in r.tensors:
        shape = [int(x) for x in reversed(t.shape)]
        tensors[t.name] = (t.tensor_type.name, shape, int(t.n_bytes), bytes(t.data.tobytes()[:8]).hex())
    meta = {}
    for k, f in r.fields.items():
        if k.startswith("GGUF."):
            continue
        tn = TYPE_NAMES[f.types[0].name]
        if tn == "arr":
            et = TYPE_NAMES[f.types[1].name]
            vals = [fmt_scalar(et, f.parts[i] if et == "str" else f.parts[i][0]) for i in f.data[:4]]
            meta[k] = ("arr[" + et + "]", "len=" + str(len(f.data)), vals)
        else:
            meta[k] = (tn, fmt_scalar(tn, f.parts[f.data[0]] if tn == "str" else f.parts[f.data[0]][0]))
    return tensors, meta


def norm_meta(meta):
    out = {}
    for k, f in meta.items():
        if f[0].startswith("arr["):
            et = f[0][4:-1]
            head = f[2].split(" | ") if len(f) > 2 and f[2] != "" else []
            out[k] = (f[0], f[1], [fmt_scalar(et, float(x)) if et in ("f32", "f64") else x for x in head])
        else:
            out[k] = (f[0], fmt_scalar(f[0], float(f[1])) if f[0] in ("f32", "f64") else f[1])
    return out


def ref_safetensors(files):
    tensors, meta = {}, {}
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
            for k, v in h.items():
                if k == "__metadata__":
                    meta.update({mk: ("str", escape(mv)) for mk, mv in v.items()})
                    continue
                b, e = v["data_offsets"]
                fh.seek(8 + n + b)
                tensors[k] = (v["dtype"], v["shape"], e - b, fh.read(min(8, e - b)).hex())
    return tensors, meta


def compare(label, got, ref):
    if got != ref:
        missing = set(ref) - set(got)
        extra = set(got) - set(ref)
        diff = [k for k in set(got) & set(ref) if got[k] != ref[k]]
        print(f"FAIL {label}: missing={len(missing)} extra={len(extra)} differ={len(diff)} e.g. {diff[:3]}")
        for k in diff[:3]:
            print("  got", got[k], "ref", ref[k])
        return False
    print(f"OK   {label}: {len(got)} entries")
    return True


ok = True
for g in sorted((ROOT / "models").glob("*/*.gguf")):
    got, meta = metine_info(g)
    ref, ref_meta = ref_gguf(g)
    ok &= compare(g.name, got, ref)
    ok &= compare(g.name + " metadata", norm_meta(meta), ref_meta)
for d in sorted((ROOT / "models").glob("*/model.safetensors.index.json")):
    shards = sorted(set(json.load(open(d))["weight_map"].values()))
    got, meta = metine_info(d.parent)
    ref, ref_meta = ref_safetensors([d.parent / s for s in shards])
    ok &= compare(d.parent.name, got, ref)
    ok &= compare(d.parent.name + " metadata", norm_meta(meta), ref_meta)
for f in sorted((ROOT / "models").glob("*/mtp.safetensors")):
    got, meta = metine_info(f)
    ref, ref_meta = ref_safetensors([f])
    ok &= compare(f.parent.name + "/" + f.name, got, ref)
    ok &= compare(f.parent.name + "/" + f.name + " metadata", norm_meta(meta), ref_meta)
sys.exit(0 if ok else 1)
