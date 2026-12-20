"""Check 1: fairer metrics for the main pilot setting.
Per edit: dragged item-weeks, exposure-weighted dragged traffic, and
persistent (still different in the final week) dragged items; same for self."""
import itertools, json
import numpy as np
import pilot_ml100k as P

counts, first, X0 = P.load(); T = counts.shape[0]; W = P.weights_path(counts, first)
K = 64; t0 = P.WARM + 2
rules = [("R0", "R1", 0.0), ("R1(λ=0.02)", "R1", 0.02), ("R1(λ=0.1)", "R1", 0.1),
         ("R2(λ=0.02)", "R2", 0.02), ("R2(λ=0.1)", "R2", 0.1)]
rows = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    act = W[P.WARM - 1] > P.EPS
    C0 = P.kmeans_init(X0[act], W[P.WARM - 1][act], K, rng)
    for name, rule, lam in rules:
        pb, _ = P.run(lambda t, C, l, w: X0, W, C0, rule, lam, P.WARM, T)
        for delta, direction in itertools.product((0.3, 0.6), ("imitate", "random")):
            erng = np.random.default_rng([seed, 1, int(delta * 10), direction == "random"])
            fn, sched = P.make_edit_world(X0, W, 0.01, delta, direction, erng, t0, T)
            pe, _ = P.run(fn, W, C0, rule, lam, P.WARM, T)
            ed = np.zeros(X0.shape[0], bool); ed[list(sched)] = True
            both = (pb[t0:] >= 0) & (pe[t0:] >= 0)
            diff = both & (pb[t0:] != pe[t0:])
            c = counts[t0:]
            ne = ed.sum()
            r = dict(seed=seed, arm=name, delta=delta, direction=direction, n_edited=int(ne),
                     drag_iw=diff[:, ~ed].sum() / ne, self_iw=diff[:, ed].sum() / ne,
                     drag_traffic=(diff * c)[:, ~ed].sum() / ne, self_traffic=(diff * c)[:, ed].sum() / ne,
                     drag_persist=diff[-1, ~ed].sum() / ne, self_persist=diff[-1, ed].sum() / ne,
                     drag_ever=diff[:, ~ed].any(0).sum() / ne)
            rows.append({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()})
json.dump(rows, open("results/check1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

from collections import defaultdict
g = defaultdict(list)
for r in rows: g[(r["delta"], r["direction"], r["arm"])].append(r)
print("delta dir arm | per edit: drag_ever | drag_iw self_iw (ratio) | drag_traffic self_traffic (ratio) | drag_persist self_persist")
for k in sorted(g):
    f = lambda x: np.mean([r[x] for r in g[k]])
    print(f"{k[0]} {k[1]:7s} {k[2]:11s} | {f('drag_ever'):.3f} | {f('drag_iw'):.2f} {f('self_iw'):.2f} ({f('drag_iw')/f('self_iw'):.2f}) | "
          f"{f('drag_traffic'):.2f} {f('self_traffic'):.2f} ({f('drag_traffic')/f('self_traffic'):.2f}) | {f('drag_persist'):.3f} {f('self_persist'):.3f}")
