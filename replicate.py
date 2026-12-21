"""Reproduce every result and figure in the paper from the files in data/.

    python replicate.py            # full run, about 10 minutes on a laptop
    python replicate.py --check    # also compare the new results with results/

Outputs are written to reproduced/ (out_screening, out_held_out, out_screening12,
out_revision, figures). The analysis scripts in code/ are run unchanged: their
SHA-256 hashes are checked against code/FROZEN_HASHES.txt first. The scripts were
written for the author's workspace, so this wrapper redirects their two data paths
(load.load and the free-answer file pattern in revision.py) to data/ before running
them. Nothing else is altered.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
OUT = os.path.join(ROOT, "reproduced")

SHIM = r'''
import glob, os, runpy, sys
import pandas as pd
ROOT, CODE = sys.argv[1], sys.argv[2]
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, CODE)
import load as _load

def load():
    df = pd.read_csv(os.path.join(DATA, "scores_long.csv"))
    fam = pd.read_csv(os.path.join(DATA, "models.csv"))[["model", "family", "qualified"]]
    rel = pd.read_csv(os.path.join(DATA, "complaints.csv"))
    return df, fam, rel

_load.load = load
_glob = glob.glob
_PREFIX = "/mnt/user-data/uploads/Noise audit ISM/Experiments and results/experiments/6_held_out/scores/"

def _redirect(pattern, *a, **k):
    if pattern.startswith(_PREFIX):
        pattern = os.path.join(DATA, "free_answer", pattern[len(_PREFIX):])
    return _glob(pattern, *a, **k)

glob.glob = _redirect
script = os.path.join(CODE, sys.argv[3])
sys.argv = [script] + sys.argv[4:]
runpy.run_path(script, run_name="__main__")
'''


def check_hashes():
    lines = open(os.path.join(CODE, "FROZEN_HASHES.txt")).read().split("\n")
    ok = True
    for ln in lines:
        parts = ln.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            digest = hashlib.sha256(open(os.path.join(CODE, parts[1]), "rb").read()).hexdigest()
            same = digest == parts[0]
            ok &= same
            print(f"  {parts[1]:12s} {'matches' if same else 'DIFFERS FROM'} frozen hash {parts[0][:12]}")
    if not ok:
        sys.exit("A frozen file was changed; stopping.")


def run(script, *args):
    print(f"\n>>> {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-c", SHIM, ROOT, CODE, script, *args], cwd=OUT, check=True)


def compare():
    """Compare reproduced JSON results with the published ones in results/."""
    pairs = [("out_screening/results.json", "results/screening/results.json"),
             ("out_held_out/results.json", "results/held_out/results.json"),
             ("out_screening12/results.json", "results/screening12/results.json"),
             ("out_screening/addendum.json", "results/screening/addendum.json"),
             ("out_held_out/addendum.json", "results/held_out/addendum.json"),
             ("out_revision/revision.json", "results/revision/revision.json")]

    def flat(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from flat(v, f"{p}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from flat(v, f"{p}[{i}]")
        else:
            yield p, o

    all_ok = True
    for new, old in pairs:
        a = dict(flat(json.load(open(os.path.join(OUT, new)))))
        b = dict(flat(json.load(open(os.path.join(ROOT, old)))))
        bad = [k for k in b if k not in a or not _same(a[k], b[k])]
        bad = [k for k in bad if "seconds" not in k and "time" not in k.lower()]
        all_ok &= not bad
        print(f"  {old}: {len(b) - len(bad)} of {len(b)} values identical" + (f"; differ: {bad[:5]}" if bad else ""))
    print("\nAll published results reproduced." if all_ok else "\nSome values differ (see above).")


def _same(x, y):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return abs(x - y) <= 1e-9 * max(1.0, abs(y))
    return x == y


if __name__ == "__main__":
    print("Checking frozen code hashes:")
    check_hashes()
    os.makedirs(OUT, exist_ok=True)
    for sample in ["screening", "held_out", "screening12"]:
        run("analysis.py", sample, f"out_{sample}")
    for sample in ["screening", "held_out"]:
        run("addendum.py", sample, f"out_{sample}")
    run("revision.py")
    run("figures.py")
    if "--check" in sys.argv:
        print("\nComparing with results/:")
        compare()
