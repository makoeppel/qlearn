"""Download the datasets the paper experiments need into ``data/`` (or ``QLEARN_PE_DATA``).

    jet      hls4ml LHC jet tagging, high-level features (OpenML 42468), via scikit-learn's fetch_openml
    collide  COLLIDE-1M (huggingface.co/datasets/fastmachinelearning/collide-1m): the first N parquet files
             of the minimum-bias folder and of one signal folder (default HH_4b), 10k events and ~700 MB each
    small    the UCI mirrors and Fashion-MNIST used by data.py (also fetched on first use)

Usage
    python download.py jet collide --signal HH_4b --files 2
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import data  # noqa: E402

COLLIDE_REPO = "fastmachinelearning/collide-1m"


def get_jet():
    t = data.load_jet()
    print(t.describe())


def get_collide(signal: str, n_files: int, background: str = "minbias"):
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(COLLIDE_REPO, repo_type="dataset")
    out = os.path.join(data.DATA, "collide")
    for folder in (background, signal):
        chosen = sorted(f for f in files if f.startswith(folder + "/") and f.endswith(".parquet"))[:n_files]
        if not chosen:
            folders = sorted({f.split("/")[0] for f in files if "/" in f})
            raise SystemExit(f"no parquet files in folder {folder!r}; folders: {folders}")
        for f in chosen:
            p = hf_hub_download(COLLIDE_REPO, f, repo_type="dataset", local_dir=out)
            print(f"{f} -> {p} ({os.path.getsize(p) / 1e6:.0f} MB)")
    # show the Level-1 columns, so that data.COLLIDE_OBJECTS can be checked against the real schema
    import pyarrow.parquet as pq

    l1 = [c for c in pq.read_schema(p).names if c.startswith("L1T_")]
    print(f"{len(l1)} L1T columns:", " ".join(l1))
    t = data.load_task(f"collide_{signal}")
    print(t.describe())


def get_small():
    for name in ["pima", "sonar", "ionosphere", "wine_quality", "abalone", "fashion14"]:
        print(data.load_task(name).describe())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=["jet", "collide", "small"])
    p.add_argument("--signal", default="HH_4b", help="COLLIDE signal folder")
    p.add_argument("--files", type=int, default=2, help="COLLIDE parquet files per folder (10k events each)")
    a = p.parse_args(argv)
    if "jet" in a.what:
        get_jet()
    if "collide" in a.what:
        get_collide(a.signal, a.files)
    if "small" in a.what:
        get_small()


if __name__ == "__main__":
    main()
