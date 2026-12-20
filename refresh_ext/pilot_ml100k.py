"""Stage A pilot: does an item edit force UNEDITED items to change semantic code
under a Kuaishou-style periodic codebook refresh (arXiv 2608.21012, Sec. 3.4)?

Mechanism check only (see 刷新外部性-实验一范围说明.md, Sec. 2.5).
Paired worlds: identical exposure stream, init and seed; the only difference is
that selected items' content vectors change from their edit period onward.
numpy only.
"""
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "local-data" / "ml-100k.zip"

GAMMA, ALPHA, EPS = 0.9, 0.5, 0.25   # weight EMA, center EMA, drop threshold
WARM = 4                             # warm-up weeks used for k-means init
DIM = 32


def load():
    with zipfile.ZipFile(DATA) as z:
        d = np.loadtxt(z.open("ml-100k/u.data"), dtype=np.int64)
    u, i, ts = d[:, 0] - 1, d[:, 1] - 1, d[:, 3]
    nu, ni = u.max() + 1, i.max() + 1
    wk = (ts - ts.min()) // (7 * 86400)
    T = wk.max() + 1
    counts = np.zeros((T, ni))
    np.add.at(counts, (wk, i), 1)
    first = np.full(ni, T)
    np.minimum.at(first, i, wk)
    # Fixed "content" vectors: SVD of the binary user-item matrix (CID-style).
    R = np.zeros((nu, ni))
    R[u, i] = 1.0
    R -= R.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(R, full_matrices=False)
    X = (Vt[:DIM].T * S[:DIM])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return counts, first, X


def weights_path(counts, first):
    """Eq. (7) and (10): log-compressed exposure, EMA, decay when absent."""
    T, n = counts.shape
    W = np.zeros((T, n))
    w = np.zeros(n)
    for t in range(T):
        p = counts[t]
        a = 1 + np.log10(np.maximum(p, 1))
        new = first == t
        seen = (p > 0) & ~new
        w = np.where(new, a, np.where(seen, GAMMA * w + (1 - GAMMA) * a, GAMMA * w))
        w[first > t] = 0
        W[t] = w
    return W


def sqd(X, C):
    return (X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]


def kmeans_init(X, w, K, rng, iters=30):
    idx = [rng.choice(len(X), p=w / w.sum())]
    for _ in range(K - 1):  # weighted k-means++
        d = np.clip(sqd(X, X[idx]).min(1), 0, None) * w
        idx.append(rng.choice(len(X), p=d / d.sum()))
    C = X[idx].copy()
    for _ in range(iters):
        a = sqd(X, C).argmin(1)
        for k in range(K):
            m = a == k
            if m.any():
                C[k] = (w[m, None] * X[m]).sum(0) / w[m].sum()
    return C


def run(Xt_fn, W, C0, rule, lam, t_start, T):
    """One world. Xt_fn(t, state) -> item vectors at period t.
    rule: 'R1' (anchor = ref in previous codebook, Eq. 11/14),
          'R2' (anchor = last published code), 'R3' (frozen codebook).
    Returns pub[T, n] (-1 when inactive) and per-period switch counts."""
    n = W.shape[1]
    C = C0.copy()
    last = np.full(n, -1)
    pub = np.full((T, n), -1)
    switches = np.zeros(T, dtype=int)
    for t in range(t_start, T):
        act = W[t] > EPS
        X = Xt_fn(t, C, last, W[t])
        Xa, wa = X[act], W[t][act]
        if rule == "R3":
            s = sqd(Xa, C0).argmin(1)
        else:
            ref = sqd(Xa, C).argmin(1)
            Cn = C.copy()
            for k in np.unique(ref):
                m = ref == k
                cbar = (wa[m, None] * Xa[m]).sum(0) / wa[m].sum()
                Cn[k] = (1 - ALPHA) * C[k] + ALPHA * cbar
            C = Cn
            D = sqd(Xa, C)
            if lam > 0:
                if rule == "R1":
                    anchor = ref
                else:
                    la = last[act]
                    anchor = np.where(la >= 0, la, ref)
                pen = lam * wa[:, None] * (np.arange(C.shape[0])[None, :] != anchor[:, None])
                D = D + pen
            s = D.argmin(1)
        ids = np.flatnonzero(act)
        had = last[ids] >= 0
        switches[t] = int((s[had] != last[ids][had]).sum())
        last[ids] = s
        pub[t, ids] = s
    return pub, switches


def make_edit_world(X0, W, rate, delta, direction, rng, t0, T):
    """Returns Xt_fn for the edit world and the edit schedule {item: t}."""
    n = len(X0)
    sched = {}
    for t in range(t0, T - 1):  # no edits in the final period (stable tail)
        act = np.flatnonzero((W[t] > EPS))
        cand = np.setdiff1d(act, list(sched))
        k = max(1, int(round(rate * len(act))))
        for i in rng.choice(cand, size=min(k, len(cand)), replace=False):
            sched[int(i)] = t
    by_t = {}
    for i, t in sched.items():
        by_t.setdefault(t, []).append(i)
    rnd = {i: rng.standard_normal(X0.shape[1]) for i in sched}
    X = X0.copy()

    def fn(t, C, last, w):
        if t in by_t:
            # most popular code: max total weight among currently published items
            mask = (last >= 0) & (w > EPS)
            tot = np.bincount(last[mask], weights=w[mask], minlength=C.shape[0])
            target = C[tot.argmax()] / np.linalg.norm(C[tot.argmax()])
            for i in by_t[t]:
                x = X[i]
                xi = (1 - delta) * x + delta * target
                xi /= np.linalg.norm(xi)
                if direction == "random":
                    dist = np.linalg.norm(xi - x)
                    r = rnd[i] - (rnd[i] @ x) * x
                    r /= np.linalg.norm(r)
                    xi = x + dist * r
                    xi /= np.linalg.norm(xi)
                X[i] = xi
        return X

    return fn, sched


def evaluate(pub_b, pub_e, sched, W, counts, t0):
    T, n = pub_b.shape
    edited = np.zeros(n, bool)
    edited[list(sched)] = True
    both = (pub_b[t0:] >= 0) & (pub_e[t0:] >= 0)
    diff = both & (pub_b[t0:] != pub_e[t0:])
    ever = diff.any(0)
    self_n = int((ever & edited).sum())
    drag = ever & ~edited
    drag_n = int(drag.sum())
    pop = ~edited & (W[t0:] > EPS).any(0)
    expo = counts[t0:].sum(0)
    med = np.median(expo[pop])
    tail = expo < med
    share_all = tail[pop].mean()
    share_drag = tail[drag].mean() if drag_n else np.nan
    return dict(
        n_edited=int(edited.sum()), self=self_n, dragged=drag_n,
        ratio=drag_n / self_n if self_n else np.nan,
        drag_item_periods=int((diff & ~edited[None, :]).sum()),
        tail_bias=share_drag / share_all if drag_n else np.nan,
        drag_w_mean=float(W[t0:][:, drag].mean()) if drag_n else np.nan,
        pop_w_mean=float(W[t0:][:, pop].mean()),
    )


def main(K=64, seeds=(0, 1, 2, 3, 4), out="results_K64.json"):
    counts, first, X0 = load()
    T = counts.shape[0]
    W = weights_path(counts, first)
    t0 = WARM + 2
    rules = [("R0", "R1", 0.0), ("R1", "R1", 0.02), ("R1", "R1", 0.1),
             ("R2", "R2", 0.02), ("R2", "R2", 0.1), ("R3", "R3", 0.0)]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        act = W[WARM - 1] > EPS
        C0 = np.zeros((K, DIM))
        C0 = kmeans_init(X0[act], W[WARM - 1][act], K, rng)
        for name, rule, lam in rules:
            pub_b, sw_b = run(lambda t, C, l, w: X0, W, C0, rule, lam, WARM, T)
            for rate, delta, direction in itertools.product((0.01, 0.05), (0.3, 0.6), ("imitate", "random")):
                erng = np.random.default_rng([seed, int(rate * 100), int(delta * 10), direction == "random"])
                fn, sched = make_edit_world(X0, W, rate, delta, direction, erng, t0, T)
                pub_e, _ = run(fn, W, C0, rule, lam, WARM, T)
                r = evaluate(pub_b, pub_e, sched, W, counts, t0)
                r.update(seed=seed, arm=f"{name}" + (f"(λ={lam})" if lam else ""), rule=rule, lam=lam,
                         rate=rate, delta=delta, direction=direction,
                         base_switches=int(sw_b[t0:].sum()),
                         base_active_item_periods=int((W[t0:] > EPS).sum()))
                rows.append(r)
        print("seed", seed, "done", file=sys.stderr)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


if __name__ == "__main__":
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    main(K=K, out=f"results_K{K}.json")
