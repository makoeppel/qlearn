"""Benchmark tasks for the qlearn paper experiments.

Each task returns fixed train / validation / test splits (the split does not depend on the search seed, so
every method and seed sees the same data) and the firmware input type that all candidates share.

Data sources:
    jet       hls4ml LHC jet tagging, high-level features (OpenML 42468), from ``data/dataset_42468.arff``
    digits    scikit-learn's 8x8 handwritten digits (bundled with scikit-learn)
    breast_cancer, wine   bundled with scikit-learn
    diabetes  bundled with scikit-learn (regression)
    pima, sonar, ionosphere, wine_quality, abalone   UCI datasets, mirrored in github.com/jbrownlee/Datasets
    fashion14 Fashion-MNIST (github.com/zalandoresearch/fashion-mnist), average-pooled to 14x14
    collide   COLLIDE-1M Level-1 trigger view, signal (default HH_4b) versus minimum bias, from the parquet
              files that download.py puts in data/collide/
"""

from __future__ import annotations

import gzip
import io
import os
import urllib.request
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("QLEARN_PE_DATA", os.path.join(HERE, "data"))
CACHE = os.environ.get("QLEARN_PE_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "qlearn_pe"))
JB = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
FMNIST = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


@dataclass
class Task:
    name: str
    kind: str  # "classify" | "regress"
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    input_type: str

    def describe(self):
        return (
            f"{self.name}: {self.kind}, input {self.X_train.shape[1:]}, "
            f"train/val/test {len(self.y_train)}/{len(self.y_val)}/{len(self.y_test)}, {self.input_type}"
        )


def _get(url: str) -> bytes:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, url.rsplit("/", 1)[-1])
    if not os.path.exists(path):
        data = urllib.request.urlopen(url, timeout=120).read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def _csv(url: str) -> np.ndarray:
    import pandas as pd

    return pd.read_csv(io.BytesIO(_get(url)), header=None)


def _split(X, y, kind, sizes=(0.6, 0.2, 0.2), seed=12345, n_max=None):
    from sklearn.model_selection import train_test_split

    strat = y if kind == "classify" else None
    if n_max is not None and len(y) > n_max:
        X, _, y, _ = train_test_split(X, y, train_size=n_max, random_state=seed, stratify=strat)
        strat = y if kind == "classify" else None
    tr, va, te = sizes
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=tr, random_state=seed, stratify=strat)
    strat2 = y_rest if kind == "classify" else None
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, train_size=va / (va + te), random_state=seed, stratify=strat2
    )
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def _standardize(parts):
    """Standardize feature vectors with the training split's mean and SD (the firmware sees scaled inputs)."""
    X_tr = parts[0]
    mu, sd = X_tr.mean(0), X_tr.std(0)
    sd[sd == 0] = 1.0
    return [(p - mu) / sd if i % 2 == 0 else p for i, p in enumerate(parts)]


def _tabular(name, X, y, kind, input_type="ap_fixed<12,4>", **kw):
    parts = _standardize(list(_split(np.asarray(X, float), np.asarray(y), kind, **kw)))
    return Task(name, kind, *parts, input_type)


def load_jet(n_train=100_000, n_val=20_000, n_test=50_000):
    """hls4ml LHC jet tagging (16 high-level features, 5 classes g/q/W/Z/t), standardized as in the hls4ml
    tutorial, with fixed subsampled splits."""
    cache = os.path.join(CACHE, "jet_42468.npz")
    path = os.path.join(DATA, "dataset_42468.arff")
    if not os.path.exists(cache) and not os.path.exists(path):
        # no local copy: fetch it from OpenML (needs network access to openml.org)
        from sklearn.datasets import fetch_openml

        d = fetch_openml(data_id=42468, as_frame=True, parser="auto", data_home=os.path.join(CACHE, "scikit_learn_data"))
        X = d.data.to_numpy(np.float32)
        y = d.target.astype(str).str.strip("'\"").to_numpy()
        os.makedirs(CACHE, exist_ok=True)
        np.savez(cache, X=X, y=y.astype(str), names=np.array(list(d.data.columns), dtype=str))
    if not os.path.exists(cache):
        import pandas as pd

        names, skip = [], 0
        with open(path) as f:
            for line in f:
                skip += 1
                s = line.strip()
                if s.lower().startswith("@attribute"):
                    names.append(s.split()[1].strip("'\""))
                if s.lower().startswith("@data"):
                    break
        df = pd.read_csv(path, skiprows=skip, header=None, names=names)
        y = df.pop("class").astype(str).str.strip("'\"").to_numpy()
        os.makedirs(CACHE, exist_ok=True)
        np.savez(cache, X=df.to_numpy(np.float32), y=y.astype(str), names=np.array(names[:-1], dtype=str))
    d = np.load(cache, allow_pickle=False)
    X, y = d["X"].astype(np.float64), d["y"]
    n = n_train + n_val + n_test
    sizes = (n_train / n, n_val / n, n_test / n)
    parts = _standardize(list(_split(X, y, "classify", sizes=sizes, n_max=n)))
    return Task("jet", "classify", *parts, "ap_fixed<16,6>")


# ---- COLLIDE-1M: Level-1 trigger view, signal versus minimum bias -------------------------------------------
# Objects read from the L1T view, and how many of each (leading in pT). Each column of the view is named
# L1T_<object>_<variable>; an object missing from the files is skipped with a note.
COLLIDE_OBJECTS = {"JetPuppiAK4": 6, "Electron": 2, "MuonTight": 2, "PhotonTight": 2}
COLLIDE_MET = ("PUPPIMET", "MET")
COLLIDE_VARS = ("PT", "Eta", "Phi")


def collide_features(path):
    """Fixed-length L1T features of every event of one COLLIDE parquet file: for each object type the leading
    objects' pT, eta, phi (zero-padded), the object count, the scalar sum of jet pT (HT) and the missing ET."""
    import pyarrow.parquet as pq

    cols = pq.read_schema(path).names
    l1 = [c for c in cols if c.startswith("L1T_")]
    want = []
    for obj in COLLIDE_OBJECTS:
        want += [f"L1T_{obj}_{v}" for v in COLLIDE_VARS if f"L1T_{obj}_{v}" in l1]
    met = next((m for m in COLLIDE_MET if f"L1T_{m}_PT" in l1), None)
    if met:
        want += [c for c in (f"L1T_{met}_PT", f"L1T_{met}_Phi") if c in l1]
    tab = pq.read_table(path, columns=want)
    n = tab.num_rows
    feats, names = [], []
    for obj, k in COLLIDE_OBJECTS.items():
        if f"L1T_{obj}_PT" not in tab.column_names:
            print(f"note: {path}: no L1T_{obj}_PT column, skipped")
            continue
        pts = tab.column(f"L1T_{obj}_PT").to_pylist()
        order = [np.argsort(-np.asarray(p if p is not None else [], float))[:k] for p in pts]
        for v in COLLIDE_VARS:
            name = f"L1T_{obj}_{v}"
            vals = tab.column(name).to_pylist() if name in tab.column_names else None
            m = np.zeros((n, k))
            if vals is not None:
                for i, (row, o) in enumerate(zip(vals, order, strict=True)):
                    if row:
                        m[i, : len(o)] = np.asarray(row, float)[o]
            feats.append(m)
            names += [f"{obj}{j}_{v}" for j in range(k)]
        cnt = np.array([len(p) if p else 0 for p in pts], float)[:, None]
        feats.append(cnt)
        names.append(f"n_{obj}")
        if obj.startswith("Jet"):
            feats.append(np.array([float(np.sum(p)) if p else 0.0 for p in pts])[:, None])
            names.append("HT")
    if met:
        for v in ("PT", "Phi"):
            c = f"L1T_{met}_{v}"
            if c in tab.column_names:
                col = tab.column(c).to_pylist()
                feats.append(np.array([float(x[0]) if isinstance(x, list) and x else float(x or 0) for x in col])[:, None])
                names.append(f"{met}_{v}")
    return np.hstack(feats), names


def load_collide(signal="HH_4b", background="minbias"):
    """COLLIDE-1M signal-versus-minimum-bias classification on Level-1 trigger features (pT in GeV, scaled by
    the training split's mean and SD like every tabular task)."""
    import glob

    cache = os.path.join(CACHE, f"collide_{signal}.npz")
    if not os.path.exists(cache):
        root = os.path.join(DATA, "collide")
        Xs, ys, names = [], [], None
        for label, folder in ((0, background), (1, signal)):
            files = sorted(glob.glob(os.path.join(root, folder, "*.parquet")))
            if not files:
                raise FileNotFoundError(f"no parquet files in {root}/{folder}: run download.py collide first")
            for f in files:
                X, names = collide_features(f)
                Xs.append(X)
                ys.append(np.full(len(X), label))
        os.makedirs(CACHE, exist_ok=True)
        np.savez(cache, X=np.vstack(Xs), y=np.concatenate(ys), names=np.array(names, dtype=str))
    d = np.load(cache, allow_pickle=False)
    return _tabular(f"collide_{signal}", d["X"], d["y"], "classify", input_type="ap_fixed<16,6>")


def load_fashion14(n_train=20_000, n_val=5_000, n_test=10_000):
    def images(fn):
        raw = gzip.decompress(_get(FMNIST + fn))
        return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)

    def labels(fn):
        return np.frombuffer(gzip.decompress(_get(FMNIST + fn)), np.uint8, offset=8)

    Xa, ya = images("train-images-idx3-ubyte.gz"), labels("train-labels-idx1-ubyte.gz")
    Xt, yt = images("t10k-images-idx3-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz")

    def pool(X):  # 28x28 -> 14x14 average pooling, scaled to [0, 1)
        return X.reshape(-1, 14, 2, 14, 2).mean((2, 4))[..., None] / 256.0

    rng = np.random.default_rng(12345)
    i = rng.permutation(len(ya))
    tr, va = i[:n_train], i[n_train : n_train + n_val]
    te = rng.permutation(len(yt))[:n_test]
    return Task(
        "fashion14", "classify", pool(Xa[tr]), ya[tr], pool(Xa[va]), ya[va], pool(Xt[te]), yt[te], "ap_fixed<9,1>"
    )


def load_digits():
    from sklearn.datasets import load_digits as ld

    d = ld()
    X = (d.images / 16.0)[..., None] * 0.999
    parts = _split(X, d.target, "classify")
    return Task("digits", "classify", *parts, "ap_fixed<9,1>")


def load_task(name: str) -> Task:
    from sklearn import datasets as skd

    if name == "jet":
        return load_jet()
    if name == "fashion14":
        return load_fashion14()
    if name == "digits":
        return load_digits()
    if name.startswith("collide"):
        return load_collide(*(name.split("_", 1)[1:] or ["HH_4b"]))
    if name == "breast_cancer":
        d = skd.load_breast_cancer()
        return _tabular(name, d.data, d.target, "classify")
    if name == "wine":
        d = skd.load_wine()
        return _tabular(name, d.data, d.target, "classify")
    if name == "diabetes":
        d = skd.load_diabetes()
        y = (d.target - d.target.mean()) / d.target.std()
        return _tabular(name, d.data, y, "regress")
    if name == "pima":
        a = _csv(JB + "pima-indians-diabetes.data.csv").to_numpy(float)
        return _tabular(name, a[:, :-1], a[:, -1].astype(int), "classify")
    if name == "sonar":
        a = _csv(JB + "sonar.csv")
        return _tabular(name, a.iloc[:, :-1].to_numpy(float), (a.iloc[:, -1] == "M").astype(int).to_numpy(), "classify")
    if name == "ionosphere":
        a = _csv(JB + "ionosphere.csv")
        return _tabular(name, a.iloc[:, :-1].to_numpy(float), (a.iloc[:, -1] == "g").astype(int).to_numpy(), "classify")
    if name == "wine_quality":
        a = _csv(JB + "winequality-red.csv").to_numpy(float)
        return _tabular(name, a[:, :-1], (a[:, -1] >= 6).astype(int), "classify")
    if name == "abalone":
        a = _csv(JB + "abalone.csv")
        sex = np.stack([(a[0] == s).to_numpy(float) for s in "MFI"], 1)
        X = np.hstack([sex, a.iloc[:, 1:-1].to_numpy(float)])
        y = a.iloc[:, -1].to_numpy(float)
        return _tabular(name, X, (y - y.mean()) / y.std(), "regress")
    raise KeyError(f"unknown task {name}")


TASKS = [
    "jet",
    "pima",
    "sonar",
    "ionosphere",
    "wine_quality",
    "breast_cancer",
    "wine",
    "abalone",
    "diabetes",
    "digits",
    "fashion14",
    "collide_HH_4b",
]
