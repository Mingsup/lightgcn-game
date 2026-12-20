"""去留实验一: where does dragging of unedited old items come from? (pre-registered in 去留实验计划.md)
Paired worlds vs 'full' (real exposure, no edits): noNew (no arrivals from day T0), frozenOld (old items'
weights frozen at day T0-1), edit (40 imitation edits/day, as stage B).  R1 lo, K=256, 5 seeds.
Usage: python source_b.py -> results/source_b.json"""
import json
import numpy as np
import pilot_ml100k as P
import stage_b as B

K, E, T0, T = 256, 40, B.T0, B.T
first = B.first
newm = (first >= T0) & (first < T)
old = first < T0


def main(seeds=range(5)):
    rows = []
    pres = B.PRESENT & ~newm[None]
    W_nn = P.weights_path(np.where(pres, B.SHOW, 0.0), np.where(newm, T, first))
    W_fo = B.W_BASE.copy(); W_fo[T0:, old] = B.W_BASE[T0 - 1, old]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        act = B.W_BASE[B.WARM - 1] > P.EPS
        C0 = P.kmeans_init(B.X0[act], B.W_BASE[B.WARM - 1][act], K, rng)
        if seed == 0:
            Dm = P.sqd(B.X0[act], C0); Dm.sort(1)
            lam = 0.1 * float(np.median(Dm[:, 1] - Dm[:, 0])) / float(np.median(B.W_BASE[B.WARM - 1][act]))
            print(f"lambda lo {lam:.4f}", flush=True)
        sched = B.schedule(E, np.random.default_rng([seed, E]))
        ed = np.zeros(B.n, bool); ed[list(sched)] = True
        O = old & ~ed
        X = lambda t, C, l, w: B.X0
        pf, _ = P.run(X, B.W_BASE, C0, "R1", lam, B.WARM, T)
        worlds = {"noNew": P.run(X, W_nn, C0, "R1", lam, B.WARM, T)[0],
                  "frozenOld": P.run(X, W_fo, C0, "R1", lam, B.WARM, T)[0],
                  "edit": P.run(B.edit_fn(sched, 0.3, "imitate", np.random.default_rng([seed, 7])),
                                B.W_BASE, C0, "R1", lam, B.WARM, T)[0]}
        a = pf[T0:]
        nat = ((a[1:] != a[:-1]) & (a[1:] >= 0) & (a[:-1] >= 0))[:, O].sum()
        r = dict(seed=seed, lam=lam, n_old_unedited=int(O.sum()), n_arrivals=int(newm.sum()), n_edits=len(sched),
                 natural_switches_full=int(nat),
                 old_active_itemdays_full=int((a[:, O] >= 0).sum()))
        for name, pw in worlds.items():
            b = pw[T0:]
            diff = (a >= 0) & (b >= 0) & (a != b)
            r[f"{name}_ever"] = int(diff[:, O].any(0).sum())
            r[f"{name}_itemdays"] = int(diff[:, O].sum())
            r[f"{name}_lastday"] = int(diff[-1, O].sum())
        r["per_arrival"] = r["noNew_ever"] / r["n_arrivals"]
        r["per_edit"] = r["edit_ever"] / r["n_edits"]
        print(r, flush=True)
        rows.append(r)
    (B.ROOT / "results" / "source_b.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
