"""Training-only ML-100K loader, content features and fixed projection."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
from pathlib import Path
import sys
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
sys.path.insert(0, str(HERE.parents[1] / "round2"))
from common import DATA, inner_split, kernel, matrices, FOLDS, SEEDS

ZIP_SHA = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def plan_hash():
    # Canonical LF for git clients that check out CRLF.
    return hashlib.sha256((HERE / "plan.md").read_text(encoding="utf8").encode()).hexdigest()


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1)


def encoder():
    a = np.random.default_rng(20261219).normal(size=(32, 24))
    return np.ascontiguousarray(np.linalg.qr(a)[0].T, dtype="f")


def load(fold):
    if fold not in FOLDS or hashlib.sha256(DATA.read_bytes()).hexdigest() != ZIP_SHA:
        raise ValueError("Unexpected split or ML-100K archive")
    base = np.zeros((943, 1682), dtype="i1")
    genres = np.zeros((1682, 19))
    with zipfile.ZipFile(DATA) as archive:
        with archive.open(f"ml-100k/u{fold}.base") as src:
            u, i, stars = np.loadtxt(src, dtype=int, usecols=(0, 1, 2)).T
            base[u-1, i-1] = stars
        with archive.open("ml-100k/u.item") as src:
            for line in src:
                fields = line.rstrip().split(b"|")
                genres[int(fields[0])-1] = list(map(int, fields[-19:]))
    assert np.count_nonzero(base) == 80000
    tr, va = inner_split(base, fold)
    C = kernel(tr)
    vals, vec = np.linalg.eigh(C @ C.T)
    style = (C.T @ vec[:, -5:]) / np.sqrt(vals[-5:])
    style *= np.sign(style[np.abs(style).argmax(0), np.arange(5)])
    z0 = np.column_stack((.8*unit(genres), .6*unit(style))).astype("f")
    return tr, va, matrices(C)[3].astype("f"), z0
