import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_layers import compare, read_dump, write_dump

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/mlx-community__Qwen3.8-27B-4bit"
REF = ROOT / ".tmp/layers_ref.bin"
MLX = ROOT / ".tmp/layers_mlx.bin"
TOL = 2e-3
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ref"
WEIGHTS = MODEL if BACKEND == "ref" else ROOT / "models/qwen3.8-27b-m5w"

model, tok = load(str(MODEL))
model.set_dtype(mx.float32)
prompt = tok.apply_chat_template([{"role": "user", "content": "Name three rivers in Asia."}],
                                 add_generation_prompt=True, enable_thinking=False)
lm = model.language_model.model
cache = make_prompt_cache(model)
h = lm.embed_tokens(mx.array([prompt]))
fa_mask = create_attention_mask(h, cache[lm.fa_idx])
ssm_mask = create_ssm_mask(h, cache[lm.ssm_idx])
rows = []
for layer, c in zip(lm.layers, cache):
    h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=c)
    rows.append(np.array(h[0, -1].astype(mx.float32)))
if BACKEND == "ref":
    rows.append(np.array(lm.norm(h)[0, -1].astype(mx.float32)))
REF.parent.mkdir(exist_ok=True)
write_dump(MLX, rows)

subprocess.run([str(ROOT / "build/qwen_dump"), BACKEND, str(WEIGHTS), str(ROOT / ".tmp/layers_logits.bin"), "0", str(REF)],
               input=" ".join(map(str, prompt)).encode(), check=True, capture_output=True)
ref, ml = read_dump(REF), read_dump(MLX)
bad = compare(ref, ml, TOL)

broken = ref.copy()
broken[30] *= 1.01
detected = compare(broken, ml, TOL)
nan_dump = ref.copy()
nan_dump[40, 7] = np.nan
nan_detected = compare(nan_dump, ml, TOL)
for p in (REF, MLX, ROOT / ".tmp/layers_logits.bin"):
    p.unlink()
ok = bad is None and detected == 30 and nan_detected == 40
print(f"{'OK' if ok else 'FAIL'}: {BACKEND} vs mlx first bad row={bad}; injected error at row 30 detected at "
      f"row={detected}; injected NaN at row 40 detected at row={nan_detected}")
sys.exit(0 if ok else 1)
