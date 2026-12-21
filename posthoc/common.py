"""Paths and data loading shared by the scripts in posthoc/."""
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))      # core.py, unchanged from v1.0.0
DATA = os.path.join(ROOT, "data")
CAPTION = "Post hoc: written after the main results were known (added in v1.1.0)."

def ratings():
    return pd.read_csv(os.path.join(DATA, "scores_long.csv"))

def complaints():
    return pd.read_csv(os.path.join(DATA, "complaints.csv")).set_index("complaint_id")

def outdir():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reproduced", "out_posthoc")
    os.makedirs(d, exist_ok=True)
    return d
