import subprocess
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_layers import compare, read_dump

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "models/ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"
M5W = ROOT / "models/qwen3.8-27b-iq3s-m5w"
TMP = ROOT / ".tmp"
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "gpu"
N_GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 256
LAYER_TOL = 2e-3

tok = AutoTokenizer.from_pretrained(str(M5W))
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a short story about a lighthouse keeper who finds a message in a bottle."}],
                                 add_generation_prompt=True, enable_thinking=False, tokenize=False)
prompt = tok.encode(prompt, add_special_tokens=False)
print(f"prompt tokens: {len(prompt)}")
TMP.mkdir(exist_ok=True)
ids = " ".join(map(str, prompt)).encode()
files = {k: TMP / f"gguf_{k}.bin" for k in ("ref_logits", "ref_layers", "got_logits", "got_layers")}


def run(cmd):
    p = subprocess.run(cmd, input=ids, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-4000:])
        raise SystemExit(f"FAIL: {cmd[0]} exited {p.returncode}")
    return [int(x) for x in p.stdout.decode().split()]


ref_ids = run([str(ROOT / "build/llama_dump"), str(GGUF), str(files["ref_logits"]), str(N_GEN), str(files["ref_layers"])])
if BACKEND == "gpu-greedy":
    got_ids = run([str(ROOT / "build/qwen_dump"), "gpu-greedy", str(M5W), str(files["got_logits"]), str(N_GEN)])
else:
    got_ids = run([str(ROOT / "build/qwen_dump"), "gpu", str(M5W), str(files["got_logits"]), str(N_GEN), str(files["got_layers"])])
ok = True
if BACKEND == "gpu":
    bad = compare(read_dump(files["got_layers"]), read_dump(files["ref_layers"]), LAYER_TOL)
    ref_l, got_l = np.fromfile(files["ref_logits"], np.float32), np.fromfile(files["got_logits"], np.float32)
    diff = np.abs(ref_l - got_l)
    top2 = np.sort(ref_l)[-2:]
    print(f"last prompt position logits: max_abs_diff={diff.max():.4g} mean_abs_diff={diff.mean():.4g} "
          f"ref_range=[{ref_l.min():.3g},{ref_l.max():.3g}] argmax ref={ref_l.argmax()} got={got_l.argmax()} "
          f"ref_top1-top2={top2[1] - top2[0]:.4g}")
    ok = bad is None and ref_l.argmax() == got_l.argmax() and diff.max() < 0.05
for f in files.values():
    f.unlink(missing_ok=True)
match = next((i for i, (a, b) in enumerate(zip(got_ids, ref_ids)) if a != b), min(len(got_ids), len(ref_ids)))
print(f"greedy tokens identical to llama.cpp: {match}/{N_GEN}")
print("text:", repr(tok.decode(got_ids[:80])))
ok = ok and len(got_ids) == N_GEN and match == N_GEN
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
