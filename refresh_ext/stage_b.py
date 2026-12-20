"""Stage B: Kuaishou-style daily codebook refresh on KuaiRec 2.0.
Real daily exposure (show_cnt), char TF-IDF content vectors, simulated edits.
Three paired worlds per (rule, seed):
  base   : no edits
  edit   : E items/day get a content edit (imitate or random, delta 0.3)
  shock  : E items/day get an exposure shock (show x10 for 7 days), no content
           change -- control for 'is the codebook just fragile to anything'.
Usage: python stage_b.py K E seeds"""
import json, sys
from pathlib import Path
import numpy as np
import pilot_ml100k as P

ROOT = Path(__file__).resolve().parent
z = np.load(ROOT.parent / "local-data" / "kuairec" / "prep.npz")
X0, SHOW, PRESENT = z["X"], z["show"], z["present"]
T, n = SHOW.shape
WARM, T0, T1 = 7, 10, 56          # warm-up days, edit window [T0, T1)
first = np.where(PRESENT.any(0), PRESENT.argmax(0), T)


def weights(show):
    return P.weights_path(np.where(PRESENT, show, 0.0), first)


W_BASE = weights(SHOW)


def schedule(E, rng):
    sched, used = {}, set()
    for t in range(T0, T1):
        act = np.flatnonzero(W_BASE[t] > P.EPS)
        cand = np.array([i for i in act if i not in used])
        for i in rng.choice(cand, size=min(E, len(cand)), replace=False):
            sched[int(i)] = t; used.add(int(i))
    return sched


def edit_fn(sched, delta, direction, rng):
    by_t = {}
    for i, t in sched.items(): by_t.setdefault(t, []).append(i)
    rnd = {i: rng.standard_normal(X0.shape[1]) for i in sched}
    X = X0.copy()
    def fn(t, C, last, w):
        if t in by_t:
            m = (last >= 0) & (w > P.EPS)
            tot = np.bincount(last[m], weights=w[m], minlength=C.shape[0])
            tg = C[tot.argmax()] / np.linalg.norm(C[tot.argmax()])
            for i in by_t[t]:
                x = X[i]; xi = (1 - delta) * x + delta * tg; xi /= np.linalg.norm(xi)
                if direction == "random":
                    dist = np.linalg.norm(xi - x); r = rnd[i] - (rnd[i] @ x) * x
                    xi = x + dist * r / np.linalg.norm(r); xi /= np.linalg.norm(xi)
                X[i] = xi
        return X
    return fn


def shock_weights(sched):
    s = SHOW.copy()
    for i, t in sched.items():
        s[t:t + 7, i] *= 10
    return weights(s)


def compare(pb, pe, sched, label):
    ev = np.zeros(n, bool); ev[list(sched)] = True
    both = (pb[T0:] >= 0) & (pe[T0:] >= 0)
    diff = both & (pb[T0:] != pe[T0:])
    traffic = np.log1p(SHOW[T0:])            # log exposure per day as traffic weight
    ne = ev.sum()
    pop = ~ev & (W_BASE[T0:] > P.EPS).any(0)
    drag = diff.any(0) & ~ev
    expo = SHOW[T0:].sum(0)
    tail = expo < np.median(expo[pop])
    return dict(world=label, n_events=int(ne),
                self_ever=float(diff.any(0)[ev].sum() / ne), drag_ever=float(drag.sum() / ne),
                drag_ever_frac=float(drag.sum() / pop.sum()),
                self_iw=float(diff[:, ev].sum() / ne), drag_iw=float(diff[:, ~ev].sum() / ne),
                self_tr=float((diff * traffic)[:, ev].sum() / ne), drag_tr=float((diff * traffic)[:, ~ev].sum() / ne),
                self_persist=float(diff[-1, ev].sum() / ne), drag_persist=float(diff[-1, ~ev].sum() / ne),
                tail_bias=float(tail[drag].mean() / tail[pop].mean()) if drag.any() else float("nan"))


def main(K, E, seeds):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        act = W_BASE[WARM - 1] > P.EPS
        C0 = P.kmeans_init(X0[act], W_BASE[WARM - 1][act], K, rng)
        if seed == seeds[0]:
            D = P.sqd(X0[act], C0); D.sort(1)
            gap = float(np.median(D[:, 1] - D[:, 0])); wmed = float(np.median(W_BASE[WARM - 1][act]))
            lam_lo, lam_hi = 0.1 * gap / wmed, 0.5 * gap / wmed   # fixed before any edit run
            print(f"K={K} median gap {gap:.4f}, median w {wmed:.2f}, lambda {lam_lo:.4f}/{lam_hi:.4f}", flush=True)
        rules = [("R0", "R1", 0.0), ("R1-lo", "R1", lam_lo), ("R1-hi", "R1", lam_hi),
                 ("R2-lo", "R2", lam_lo), ("R2-hi", "R2", lam_hi), ("R3", "R3", 0.0)]
        sched = schedule(E, np.random.default_rng([seed, E]))
        Wsh = shock_weights(sched)
        for name, rule, lam in rules:
            pb, swb = P.run(lambda t, C, l, w: X0, W_BASE, C0, rule, lam, WARM, T)
            base_rate = float(swb[T0:].sum() / (W_BASE[T0:] > P.EPS).sum())
            for direction in ("imitate", "random"):
                fn = edit_fn(sched, 0.3, direction, np.random.default_rng([seed, 7]))
                pe, _ = P.run(fn, W_BASE, C0, rule, lam, WARM, T)
                r = compare(pb, pe, sched, f"edit-{direction}")
                r.update(seed=seed, arm=name, lam=lam, K=K, E=E, base_switch_rate=base_rate); rows.append(r)
            ps, _ = P.run(lambda t, C, l, w: X0, Wsh, C0, rule, lam, WARM, T)
            r = compare(pb, ps, sched, "shock-x10")
            r.update(seed=seed, arm=name, lam=lam, K=K, E=E, base_switch_rate=base_rate); rows.append(r)
            print(seed, name, "done", flush=True)
    out = ROOT / "results" / f"stage_b_K{K}_E{E}.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    K, E = int(sys.argv[1]), int(sys.argv[2])
    seeds = tuple(range(int(sys.argv[3]) if len(sys.argv) > 3 else 5))
    main(K, E, seeds)
