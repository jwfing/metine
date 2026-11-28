import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METINE = str(ROOT / "build/metine")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen"
MTW = str(ROOT / ("models/qwen3.8-27b-mtw" if MODEL == "qwen" else "models/inkling-2-mini-mtw"))
CACHE = ROOT / ".tmp/prompt_cache_test.bin"
DOC = (ROOT / "PRD.md").read_text()[:6000]
BASE = "Document:\n" + DOC + "\n\nQuestion: what is the main goal of this project?\nAnswer:"
LONGER = BASE + " The main goal"
TURN = BASE + " The project builds an inference engine for one Mac.\nQuestion: which two models does it support, and which GPU features does it use?\nAnswer:"


def run(prompt, cache):
    cmd = [METINE, "run", "-m", MTW, "--raw", "-p", prompt, "--temp", "0", "--presence", "0", "-n", "32"]
    if cache:
        cmd += ["--prompt-cache", str(CACHE)]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-3000:])
        raise SystemExit(f"FAIL: metine run exited {p.returncode}")
    err = p.stderr.decode()
    first = float(re.search(r"first token (\d+) ms", err).group(1))
    hit = re.search(r"prompt cache: hit, restored (\d+) tokens", err)
    return p.stdout, first, int(hit.group(1)) if hit else 0


CACHE.unlink(missing_ok=True)
ok = True
ref_base, t_nc, _ = run(BASE, False)
ref_long, _, _ = run(LONGER, False)
ref_turn, _, _ = run(TURN, False)
cases = [("miss, saves state", BASE, ref_base, False, 0), ("exact hit", BASE, ref_base, True, 200),
         ("prefix hit, 4 remaining tokens, saves the longer prefix", LONGER, ref_long, True, 200),
         ("exact hit on the longer prefix", LONGER, ref_long, True, 200),
         ("cache no longer a prefix, miss, saves state", BASE, ref_base, False, 0),
         ("prefix hit, 31 remaining tokens", TURN, ref_turn, True, 400)]
if MODEL == "inkling":
    cases = [("miss, saves state", BASE, ref_base, False, 0), ("exact hit", BASE, ref_base, True, 200),
             ("prefix hit, 4 remaining tokens, saves the longer prefix", LONGER, ref_long, True, 200),
             ("exact hit on the longer prefix", LONGER, ref_long, True, 200),
             ("cache no longer a prefix, miss", TURN, ref_turn, False, 0)]
for name, prompt, ref, want_hit, bound in cases:
    out, first, hit = run(prompt, True)
    good = out == ref and (hit > 0) == want_hit and (bound == 0 or first <= bound)
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {name}: restored {hit} tokens, first token {first:.0f} ms "
          f"(no cache {t_nc:.0f} ms), output {'identical' if out == ref else 'DIFFERS'} to the uncached run")
CACHE.unlink(missing_ok=True)
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
