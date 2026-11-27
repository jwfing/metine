import re
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
METINE = ROOT / "build/metine"
M5W = ROOT / "models/inkling-2-mini-m5w"
DRAFT = ROOT / "models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf"
N_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 256
KS = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3, 7]
LONG = " ".join(f"Record {i}: the sensor in room {i % 17} reported {i * 37 % 101} units at hour {i % 24}." for i in range(80))
tok = Tokenizer.from_file(str(M5W / "tokenizer.json"))
RAW = tok.decode(tok.encode(LONG, add_special_tokens=False).ids[:513])
PROMPTS = [
    ("Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests.", []),
    ("用三段话介绍上海的历史。", []),
    (LONG + " Summarize which rooms reported more than 90 units.", []),
    (RAW, ["--raw"]),
]


def run(prompt, extra):
    p = subprocess.run([METINE, "run", "-m", M5W, "-p", prompt, "--temp", "0", "-n", str(N_GEN)] + extra, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-3000:])
        raise SystemExit(f"FAIL: metine run {' '.join(extra)} exited {p.returncode}")
    return p.stdout, p.stderr


ok = True
for text, mode in PROMPTS:
    ref, ref_err = run(text, mode)
    n_prompt = re.search(r"prompt (\d+) tokens", ref_err).group(1)
    if mode and n_prompt != "513":
        raise SystemExit(f"FAIL: the raw prompt is {n_prompt} tokens, the case needs 512 + 1")
    for k in KS:
        got, err = run(text, mode + ["--dspark", str(DRAFT), "--spec", str(k)])
        same = got == ref
        ok &= same
        stat = re.search(r"dspark: (\d+) verify rounds.*\(([0-9.]+) tokens per round\)", err)
        rate = re.search(r"decode \d+ tokens ([0-9.]+) tok/s", err)
        print(f"{'OK  ' if same else 'FAIL'} k={k} prompt {n_prompt} tokens {text[:30]!r}: output {'identical' if same else 'differs'}; "
              f"{stat.group(1)} rounds, {stat.group(2)} tokens per round, {rate.group(1) if rate else '-'} tok/s")
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
