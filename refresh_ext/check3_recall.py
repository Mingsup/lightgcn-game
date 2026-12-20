"""Check 3: crude harm proxy. Does being dragged to another code cost an
unedited item item-level recall?

Retriever (a deliberately simple stand-in for a semantic-ID generator):
  - user code preference = counts of the user's history items per code,
    history encoded with the codebook the model was trained on;
  - decode: walk the user's codes in preference order (ties: global code
    popularity), map code -> items with the CURRENT published codes,
    rank items inside a code by last week's weight, skip seen items, top 10.
Two model states:
  stale: model trained at end of week t-1 (history encoded with t-1 codes),
         served at week t (one refresh of lag, as in daily retrain);
  fresh: history re-encoded with week-t codes (instant retrain).
Eval: each (user, item) interaction in week t whose user has >= 3 earlier
interactions; Recall@10 is a hit if the item is in the top 10.
Paired worlds: base (no edits) vs edit world, same rule/seed."""
import json, zipfile
import numpy as np
import pilot_ml100k as P

counts, first, X0 = P.load(); T = counts.shape[0]; W = P.weights_path(counts, first)
K, t0 = 64, P.WARM + 2
with zipfile.ZipFile(P.DATA) as z:
    d = np.loadtxt(z.open("ml-100k/u.data"), dtype=np.int64)
u_all, i_all, ts = d[:, 0] - 1, d[:, 1] - 1, d[:, 3]
wk = (ts - ts.min()) // (7 * 86400)
nu, ni = u_all.max() + 1, i_all.max() + 1
WUI = [dict() for _ in range(T)]
for u_, i_, t_ in zip(u_all, i_all, wk):
    WUI[t_].setdefault(int(u_), []).append(int(i_))


def ffill(pub):
    out = pub.copy()
    for t in range(1, T):
        m = out[t] < 0
        out[t][m] = out[t - 1][m]
    return out


def evaluate(pub, mode):
    """Returns per-item hits and per-item eval counts over weeks t0..T-1."""
    code = ffill(pub)
    hits = np.zeros(ni); n_eval = np.zeros(ni)
    H = np.zeros((nu, ni))
    for t in range(T):
        sel = wk == t
        if t >= t0:
            enc = code[t - 1] if mode == "stale" else code[t]
            ok = enc >= 0
            onehot = np.zeros((ni, K)); onehot[np.flatnonzero(ok), enc[ok]] = 1
            pref = H @ onehot
            cpop = (W[t - 1][:, None] * onehot).sum(0)
            # current decode table: code -> items by last-week weight
            table = {}
            cur = pub[t]
            for k in range(K):
                items = np.flatnonzero(cur == k)
                table[k] = items[np.argsort(-W[t - 1][items], kind="stable")]
            for u, its in WUI[t].items():
                if H[u].sum() < 3:
                    continue
                order = np.lexsort((-cpop, -pref[u]))
                seen = H[u] > 0
                rec = []
                for k in order:
                    for it in table[k]:
                        if not seen[it]:
                            rec.append(it)
                            if len(rec) == 10: break
                    if len(rec) == 10: break
                rec = set(rec)
                for it in its:
                    n_eval[it] += 1
                    hits[it] += it in rec
        np.add.at(H, (u_all[sel], i_all[sel]), 1)
    return hits, n_eval


rows = []
for rule, lam in [("R1", 0.02), ("R2", 0.1)]:
    for seed in range(5):
        rng = np.random.default_rng(seed)
        act = W[P.WARM - 1] > P.EPS
        C0 = P.kmeans_init(X0[act], W[P.WARM - 1][act], K, rng)
        pb, _ = P.run(lambda t, C, l, w: X0, W, C0, rule, lam, P.WARM, T)
        erng = np.random.default_rng([seed, 1, 3, False])
        fn, sched = P.make_edit_world(X0, W, 0.01, 0.3, "imitate", erng, t0, T)
        pe, _ = P.run(fn, W, C0, rule, lam, P.WARM, T)
        ed = np.zeros(ni, bool); ed[list(sched)] = True
        diff = ((pb[t0:] >= 0) & (pe[t0:] >= 0) & (pb[t0:] != pe[t0:])).any(0)
        drag = diff & ~ed
        stable_unedited = ~diff & ~ed
        for mode in ("stale", "fresh"):
            hb, nb = evaluate(pb, mode)
            he, ne_ = evaluate(pe, mode)
            assert np.array_equal(nb, ne_)
            g = lambda mask: dict(n_items=int(mask.sum()), n_eval=int(nb[mask].sum()),
                                  rec_base=float(hb[mask].sum() / max(nb[mask].sum(), 1)),
                                  rec_edit=float(he[mask].sum() / max(nb[mask].sum(), 1)))
            r = dict(rule=rule, lam=lam, seed=seed, mode=mode,
                     dragged=g(drag), unedited_undragged=g(stable_unedited), edited=g(ed),
                     all=g(np.ones(ni, bool)))
            rows.append(r)
            print(rule, lam, seed, mode,
                  {k: (v["n_items"], v["n_eval"], round(v["rec_base"], 4), round(v["rec_edit"], 4))
                   for k, v in r.items() if isinstance(v, dict)}, flush=True)
json.dump(rows, open("results/check3.json", "w"), indent=1)
