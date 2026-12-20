"""Diagnostics for the pilot: single-edit paired worlds.
Is the 'dragged' count a local externality or butterfly-effect divergence
of the EMA codebook dynamics?"""
import json, sys
import numpy as np
import pilot_ml100k as P

counts, first, X0 = P.load(); T = counts.shape[0]; W = P.weights_path(counts, first)
K = 64; TE = 12  # edit week (mid-horizon)
out = {}
for rule, lam in [("R1", 0.0), ("R1", 0.02), ("R2", 0.1)]:
    for delta in (0.02, 0.1, 0.3):
        recs = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            act0 = W[P.WARM - 1] > P.EPS
            C0 = P.kmeans_init(X0[act0], W[P.WARM - 1][act0], K, rng)
            pb, _ = P.run(lambda t, C, l, w: X0, W, C0, rule, lam, P.WARM, T)
            act = np.flatnonzero(W[TE] > P.EPS)
            erng = np.random.default_rng(100 + seed)
            for e in erng.choice(act, 40, replace=False):
                X = X0.copy()
                def fn(t, C, last, w, e=e, X=X):
                    if t == TE:
                        m = (last >= 0) & (w > P.EPS)
                        tot = np.bincount(last[m], weights=w[m], minlength=K)
                        tg = C[tot.argmax()] / np.linalg.norm(C[tot.argmax()])
                        xi = (1 - delta) * X[e] + delta * tg
                        X[e] = xi / np.linalg.norm(xi)
                    return X
                pe, _ = P.run(fn, W, C0, rule, lam, P.WARM, T)
                both = (pb >= 0) & (pe >= 0)
                diff = both & (pb != pe)
                diff[:, e] = False
                self_changed = bool(((pb[:, e] != pe[:, e]) & both[:, e]).any())
                per_t = diff[TE:].sum(1)              # dragged per week after edit
                ever = diff[TE:].any(0)
                # locality: dragged item's base code at TE equals edited item's base code at TE
                ce = pb[TE, e]
                same = ever & (pb[TE] == ce)
                recs.append(dict(self=self_changed, dragged=int(ever.sum()),
                                 same_cluster=int(same.sum()),
                                 first_week=int(per_t[0]), last_week=int(per_t[-1]),
                                 max_week=int(per_t.max())))
        key = f"{rule} λ={lam} δ={delta}"
        f = lambda k: np.array([r[k] for r in recs], float)
        out[key] = dict(n=len(recs), self_rate=f("self").mean(), any_drag=(f("dragged") > 0).mean(),
                        dragged_mean=f("dragged").mean(), dragged_median=np.median(f("dragged")),
                        dragged_p90=np.quantile(f("dragged"), .9),
                        same_cluster_share=f("same_cluster").sum() / max(f("dragged").sum(), 1),
                        week0=f("first_week").mean(), weeklast=f("last_week").mean(), weekmax=f("max_week").mean(),
                        drag_given_noself=f("dragged")[f("self") == 0].mean() if (f("self") == 0).any() else None)
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[key].items()}, flush=True)
json.dump(out, open("results/diag_single.json", "w"), indent=1, default=float)
