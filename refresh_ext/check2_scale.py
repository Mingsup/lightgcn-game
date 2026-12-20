"""Check 2: does the externality vanish as items per code grow?
Synthetic scale-up: each ML-100K item is copied m times with small vector
jitter (per-dim sd SIGMA, renormalized) and the same weekly exposure counts.
K stays 64, so items per code scales by m. Rule R1 (paper), lam=0.02."""
import json, sys
import numpy as np
import pilot_ml100k as P

SIGMA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
counts0, first0, X00 = P.load(); T = counts0.shape[0]
K, TE, t0 = 64, 12, P.WARM + 2
RULE, LAM = "R1", 0.02
out = []
for m in (1, 2, 4, 8):
    jr = np.random.default_rng(7)
    X0 = np.repeat(X00, m, axis=0)
    if m > 1:
        X0 = X0 + SIGMA * jr.standard_normal(X0.shape)
        X0 /= np.linalg.norm(X0, axis=1, keepdims=True)
    counts = np.repeat(counts0, m, axis=1); first = np.repeat(first0, m)
    W = P.weights_path(counts, first)
    n = X0.shape[0]
    single, rate = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        act0 = W[P.WARM - 1] > P.EPS
        C0 = P.kmeans_init(X0[act0], W[P.WARM - 1][act0], K, rng)
        pb, swb = P.run(lambda t, C, l, w: X0, W, C0, RULE, LAM, P.WARM, T)
        # (a) single edits at week TE, imitation, delta 0.3
        act = np.flatnonzero(W[TE] > P.EPS)
        erng = np.random.default_rng(100 + seed)
        for e in erng.choice(act, 30, replace=False):
            X = X0.copy()
            def fn(t, C, last, w, e=e, X=X):
                if t == TE:
                    mk = (last >= 0) & (w > P.EPS)
                    tot = np.bincount(last[mk], weights=w[mk], minlength=K)
                    tg = C[tot.argmax()] / np.linalg.norm(C[tot.argmax()])
                    xi = 0.7 * X[e] + 0.3 * tg
                    X[e] = xi / np.linalg.norm(xi)
                return X
            pe, _ = P.run(fn, W, C0, RULE, LAM, P.WARM, T)
            d = (pb[TE:] >= 0) & (pe[TE:] >= 0) & (pb[TE:] != pe[TE:])
            d[:, e] = False
            single.append(dict(ever=int(d.any(0).sum()), iw=int(d.sum()), persist=int(d[-1].sum())))
        # (b) fixed edit rate 1%/week, only weeks t0..17 (avoids catalog saturation)
        erng = np.random.default_rng([seed, 9])
        Wcut = W.copy()
        fn, sched = P.make_edit_world(X0, Wcut[:18], 0.01, 0.3, "imitate", erng, t0, 18)
        pe, _ = P.run(fn, W, C0, RULE, LAM, P.WARM, T)
        ed = np.zeros(n, bool); ed[list(sched)] = True
        d = (pb[t0:] >= 0) & (pe[t0:] >= 0) & (pb[t0:] != pe[t0:])
        unedited_pop = (~ed & (W[t0:] > P.EPS).any(0)).sum()
        rate.append(dict(n_edited=int(ed.sum()),
                         drag_ever_frac=float(d[:, ~ed].any(0).sum() / unedited_pop),
                         drag_iw_per_edit=float(d[:, ~ed].sum() / ed.sum()),
                         self_iw_per_edit=float(d[:, ed].sum() / ed.sum()),
                         base_switch_rate=float(swb[t0:].sum() / (W[t0:] > P.EPS).sum())))
    f = lambda L, k: float(np.mean([r[k] for r in L]))
    res = dict(m=m, items=n, items_per_code=n / K,
               single_ever=f(single, "ever"), single_ever_median=float(np.median([r["ever"] for r in single])),
               single_iw=f(single, "iw"), single_persist=f(single, "persist"),
               single_ever_frac=f(single, "ever") / n,
               rate_drag_ever_frac=f(rate, "drag_ever_frac"), rate_drag_iw_per_edit=f(rate, "drag_iw_per_edit"),
               rate_self_iw_per_edit=f(rate, "self_iw_per_edit"), base_switch_rate=f(rate, "base_switch_rate"))
    out.append(res)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
json.dump(out, open(f"results/check2_sigma{SIGMA}.json", "w"), indent=1)
