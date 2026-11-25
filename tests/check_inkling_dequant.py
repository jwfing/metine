import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "models/thinkingmachines__Inkling-2-Mini/model-00001-of-00001.safetensors"
EXPERTS = [0, 77, 127]


class Fp32Model:
    def get_parameter(self, name):
        return torch.zeros(1, dtype=torch.float32)


def reference(f, prefix):
    names = [prefix + "_weight", prefix + "_weight_scale", prefix + "_weight_amax", prefix + "_weight_outer_scale_denominator"]
    keys = set(f.keys())
    inputs = {}
    for n in names:
        if n not in keys:
            continue
        if n.endswith("denominator"):
            inputs[n] = [f.get_tensor(n)]
        elif n.endswith("amax"):
            inputs[n] = [f.get_tensor(n)[EXPERTS]]
        else:
            sl = f.get_slice(n)
            inputs[n] = [torch.stack([sl[e] for e in EXPERTS])]
    out = Inkling2LoopDequantizeExperts().convert(inputs, names, ["out"], model=Fp32Model(), full_layer_name="out")
    return out["out"].float().numpy(), "_weight_amax" in str(inputs.keys())


ok = True
with safe_open(str(FILE), framework="pt") as f:
    for layer in [0, 19, 20, 23]:
        for which in ["w13", "w2"]:
            prefix = f"model.llm.layers.{layer}.mlp.experts.{which}"
            ref, nvfp4 = reference(f, prefix)
            rows = ref.shape[1]
            picks = [(i, e, r) for i, e in enumerate(EXPERTS) for r in (0, rows // 2, rows - 1)]
            lines = "".join(f"expert {prefix} {e * rows + r}\n" for _, e, r in picks)
            p = subprocess.run([str(ROOT / "build/dequant_dump"), str(FILE)], input=lines.encode(), capture_output=True)
            if p.returncode != 0:
                sys.stderr.write(p.stderr.decode()[-2000:])
                raise SystemExit("FAIL: dequant_dump")
            got = np.frombuffer(p.stdout, dtype=np.float32).reshape(len(picks), -1)
            want = np.stack([ref[i, r] for i, _, r in picks])
            diff = float(np.max(np.abs(got - want)))
            good = got.shape == want.shape and np.array_equal(got, want)
            ok &= good
            print(f"{'OK  ' if good else 'FAIL'} layer {layer:2d} {which:3s} {'NVFP4' if nvfp4 else 'MXFP8'}: {len(picks)} rows x {want.shape[1]} "
                  f"bit-exact={good} max_abs_diff={diff:.3g} range=[{want.min():.3g},{want.max():.3g}]")
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
