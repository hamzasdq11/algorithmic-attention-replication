"""Attach the public complaint narratives to data/complaints.csv.

The package does not redistribute complaint narratives. They are public in the
CFPB Consumer Complaint Database and can be joined by complaint ID:

    python scripts/fetch_narratives.py                      # downloads the CFPB bulk file (about 1.5 GB zipped)
    python scripts/fetch_narratives.py --zip complaints.csv.zip   # or use a copy you already have

Writes data/complaints_with_narratives.csv. The CFPB can remove a narrative after
publication; any ID whose narrative is no longer public is listed at the end.
Bulk file: https://files.consumerfinance.gov/ccdb/complaints.csv.zip
"""
import argparse
import os
import sys
import urllib.request
import zipfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="path to complaints.csv.zip (downloaded if omitted)")
    a = ap.parse_args()
    path = a.zip
    if path is None:
        path = os.path.join(ROOT, "complaints.csv.zip")
        if not os.path.exists(path):
            print(f"Downloading {URL} ...", flush=True)
            urllib.request.urlretrieve(URL, path)
    ids = pd.read_csv(os.path.join(ROOT, "data", "complaints.csv"))
    want = set(ids.complaint_id.astype(int))
    found = []
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as fh:
            for chunk in pd.read_csv(fh, chunksize=200_000, dtype=str,
                                     usecols=["Complaint ID", "Consumer complaint narrative"]):
                chunk["Complaint ID"] = chunk["Complaint ID"].astype(int)
                hit = chunk[chunk["Complaint ID"].isin(want)]
                if len(hit):
                    found.append(hit)
    got = pd.concat(found) if found else pd.DataFrame(columns=["Complaint ID", "Consumer complaint narrative"])
    got = got.rename(columns={"Complaint ID": "complaint_id", "Consumer complaint narrative": "narrative"})
    out = ids.merge(got, on="complaint_id", how="left")
    out.to_csv(os.path.join(ROOT, "data", "complaints_with_narratives.csv"), index=False)
    missing = out[out.narrative.isna()].complaint_id.tolist()
    print(f"{len(out) - len(missing)} of {len(out)} narratives found; written to data/complaints_with_narratives.csv")
    if missing:
        print("No public narrative for:", ", ".join(map(str, missing)))


if __name__ == "__main__":
    sys.exit(main())
