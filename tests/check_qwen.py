import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/mlx-community__Qwen3.8-27B-4bit"
DUMP = ROOT / "build/qwen_dump"
LOGITS = ROOT / ".tmp/qwen_logits.bin"
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ref"
N_GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 256
WEIGHTS = MODEL if BACKEND == "ref" else ROOT / "models/qwen3.8-27b-m5w"

model, tok = load(str(MODEL))
model.set_dtype(mx.float32)
messages = [{"role": "user", "content": "Write a short story about a lighthouse keeper who finds a message in a bottle."}]
prompt = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
print(f"prompt tokens: {len(prompt)}")

cache = make_prompt_cache(model)
ref_logits = model(mx.array([prompt]), cache=cache)[0, -1].astype(mx.float32)
mx.eval(ref_logits)
ref_first = np.array(ref_logits)
ref_ids = []
logits = ref_logits
for _ in range(N_GEN):
    nxt = int(mx.argmax(logits).item())
    ref_ids.append(nxt)
    logits = model(mx.array([[nxt]]), cache=cache)[0, -1].astype(mx.float32)
    mx.eval(logits)

LOGITS.parent.mkdir(exist_ok=True)
proc = subprocess.run([str(DUMP), BACKEND, str(WEIGHTS), str(LOGITS), str(N_GEN)], input=" ".join(map(str, prompt)).encode(),
                      capture_output=True, check=True)
got_ids = [int(x) for x in proc.stdout.decode().split()]
if BACKEND == "gpu-greedy":
    match = next((i for i, (a, b) in enumerate(zip(got_ids, ref_ids)) if a != b), len(ref_ids))
    ok = len(got_ids) == N_GEN and match == N_GEN
    print(f"greedy tokens identical (on-GPU argmax, 16-step chunks): {match}/{N_GEN}")
    print("OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
got_first = np.fromfile(LOGITS, dtype=np.float32)
LOGITS.unlink()

diff = np.abs(got_first - ref_first)
top2 = np.sort(ref_first)[-2:]
print(f"last prompt position logits: max_abs_diff={diff.max():.4g} mean_abs_diff={diff.mean():.4g} "
      f"ref_range=[{ref_first.min():.3g},{ref_first.max():.3g}] argmax ref={ref_first.argmax()} got={got_first.argmax()} "
      f"ref_top1-top2={top2[1] - top2[0]:.4g}")
match = next((i for i, (a, b) in enumerate(zip(got_ids, ref_ids)) if a != b), len(ref_ids))
print(f"greedy tokens identical: {match}/{N_GEN}")
print("text:", repr(tok.decode(got_ids[:80])))
ok = len(got_ids) == N_GEN and match == N_GEN and got_first.argmax() == ref_first.argmax() and diff.max() < 0.05
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
