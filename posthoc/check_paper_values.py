"""Compare each number in paper_values.csv (as printed in the paper) with the computed result, after rounding.
Usage: python posthoc/check_paper_values.py [DIR with the posthoc result files; default results/posthoc]"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results", "posthoc")

def get(o, path):
    if "+" in path:
        return sum(get(o, p) for p in path.split("+"))
    for k in path.split("/"):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return float(o)

files, bad, n = {}, 0, 0
for r in csv.DictReader(open(os.path.join(HERE, "paper_values.csv"))):
    f = r["result_file"]
    files.setdefault(f, json.load(open(os.path.join(DIR, f))))
    v = get(files[f], r["path"]) * float(r["scale"]); n += 1
    if abs(v - float(r["reported"])) > 0.5 * 10 ** -int(r["decimals"]) + 1e-9:
        bad += 1; print(f"  MISMATCH {r['section']} {r['quantity']}: paper {r['reported']}, computed {v:.4f}")
print(f"  {n - bad} of {n} printed values match the computed results after rounding")
sys.exit(1 if bad else 0)
