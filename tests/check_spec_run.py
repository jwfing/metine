import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METINE = str(ROOT / "build/metine")
MTW = str(ROOT / "models/qwen3.8-27b-mtw")
N = sys.argv[1] if len(sys.argv) > 1 else "128"
PROMPTS = ["Write a JavaScript debounce function and show how to use it with a search input.",
           "Explain how a refrigerator works to a ten-year-old."]
MODES = [("greedy, presence 1.5", ["--temp", "0", "--presence", "1.5"]),
         ("temp 0.001 top-k 0 presence 1.5", ["--temp", "0.001", "--top-k", "0", "--presence", "1.5"]),
         ("temp 0.001 top-k 20 repeat 1.1", ["--temp", "0.001", "--top-k", "20", "--presence", "0", "--repeat", "1.1"])]


def run(prompt, extra, spec):
    p = subprocess.run([METINE, "run", "-m", MTW, "-p", prompt, "--no-think", "-n", N, "--spec", spec] + extra, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-3000:])
        raise SystemExit(f"FAIL: metine run exited {p.returncode}")
    path = [l for l in p.stderr.decode().splitlines() if "sampling path" in l]
    return p.stdout, path[0].split("path: ")[-1] if path else "?"


ok = True
for prompt in PROMPTS:
    for name, extra in MODES:
        ref, ref_path = run(prompt, extra, "0")
        got, got_path = run(prompt, extra, "2")
        same = ref == got and got_path == "cpu acceptance, mtp speculative"
        ok &= same
        print(f"{'OK  ' if same else 'FAIL'} {name:34s} {prompt[:30]!r}: --spec 2 ({got_path}) vs --spec 0 ({ref_path}) "
              f"{'identical' if ref == got else 'DIFFER'}, {len(ref)} bytes")
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
