"""Read-only, exploratory cross-check of the saved second-round experiments."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "refresh_ext" / "results"
SEEDS = range(5)


def take_first(u, i):
    out = np.zeros(len(u), bool)
    _, idx = np.unique(u.astype(np.int64) * (int(i.max()) + 1) + i, return_index=True)
    out[idx] = True
    return out


def hits(mask, x, y):
    return np.array([np.count_nonzero(v & mask) for v in (x, y)])


def c2(pairs):
    u, i = pairs[0][0]["user"], pairs[0][0]["item"]
    first = take_first(u, i)
    print("Requests, users, unique pairs, rows for 4247, distinct targets of 4247:",
          len(i), len(np.unique(u)), first.sum(), (u == 4247).sum(), len(np.unique(i[u == 4247])))
    totals = {}

    def record(key, mask, x, y):
        totals.setdefault(key, []).append(np.stack([hits(mask & cut, x, y)
                                   for cut in (True, first, u != 4247)]))

    for s, (z, _) in enumerate(pairs):
        assert np.array_equal(i, z["item"]) and np.array_equal(u, z["user"])
        n, a = z["code_base"], z["code_edit"]
        assert np.array_equal(z["code_hyb"], np.where(z["edited"], a, n))
        uned = ~z["edited"][i]
        dragged = uned & (n[i] != a[i])
        old = z["code36"][i]
        for scheme, start in (("orig", "N"), ("common", "H")):
            for mode in ("stale", "retrain"):
                for metric in ("hit", "ndcg"):
                    assert np.array_equal(z[f"{scheme}_N_{mode}_{metric}"],
                                          z[f"{scheme}_Nrep_{mode}_{metric}"])
                x, y = (z[f"{scheme}_{arm}_{mode}_hit"] for arm in (start, "A"))
                stable = uned & ~dragged
                if scheme == "orig":
                    stable &= z["sid2_base"][i] == z["sid2_edit"][i]
                name = scheme + " " + start + "->A " + mode + " "
                for group, mask in {"all": True, "uned": uned, "drag": dragged,
                                    "stable": stable, "stable8800": stable & (i == 8800),
                                    "drag-old": dragged & (old >= 0),
                                    "drag-no-old": dragged & (old < 0),
                                    "drag-lose": dragged & (old >= 0) & (old == n[i])}.items():
                    record(name + group, mask, x, y)
                if scheme == "common" and mode == "retrain":
                    ranks = []
                    for arm, hit in zip(("H", "A"), (x, y)):
                        nd = z[f"common_{arm}_retrain_ndcg"]
                        rank = np.full(len(nd), 11)
                        rank[hit] = np.rint(np.exp2(1 / nd[hit])-1).astype(int)
                        np.testing.assert_allclose(nd, hit / np.log2(1+rank))
                        ranks.append(rank)
                    for cutoff in (1, 5, 9):
                        for g, m in (("drag", dragged), ("stable", stable)):
                            record(name+g+f"@{cutoff}", m, ranks[0] <= cutoff, ranks[1] <= cutoff)
                    if s == 4:
                        q = stable & (i == 6245)
                        dropped = q & (ranks[0] == 10) & ~y
                        print("Seed4 stable, minus 4247, first, 6245, 6245 of 4247:",
                              [hits(m, x, y).tolist() for m in
                               (stable, stable & (u != 4247), stable & first, q, q & (u == 4247))])
                        print("Seed4 video 6245 H rank10 to A outside top10, users:",
                              dropped.sum(), np.unique(u[dropped]).tolist())
    print("Counts: original; first user-item in window; omit 4247; original net by seed")
    for key, rows in totals.items():
        t = np.stack(rows)
        print(key, t.sum(0).tolist(), (t[:, 0, 1]-t[:, 0, 0]).tolist())


def distances(c, X):
    # Same unweighted, fixed day-57 N member means as recover_c, not online EMA centers.
    base = c["code_base"]
    centers = np.zeros((256, X.shape[1]))
    for j in np.unique(base[base >= 0]):
        centers[j] = X[base == j].mean(0)
    d = (X*X).sum(1)[:, None] - 2 * X @ centers.T + (centers*centers).sum(1)
    d[:, np.bincount(base[base >= 0], minlength=256) == 0] = np.inf
    d0 = d[np.arange(len(base)), base].copy()
    d[np.arange(len(base)), base] = np.inf
    return d, d0


def migration(pairs):
    z = np.load(ROOT / "local-data" / "kuairec" / "prep.npz")
    author = z["author"]
    gaps, masks, random_gaps, nearest = [], [], [], []
    for s, (c, r) in enumerate(pairs):
        assert np.array_equal(c["code_base"], r["code_base"])
        cand = c["code_edit"]
        d, d0 = distances(c, z["X"])
        drag = (c["code_hyb"] != cand)
        eligible = drag & (r["tier"] >= 0)
        orig = c["code36"]
        lose = eligible & (orig == c["code_base"]) & (orig >= 0)
        m = r["moved"]
        assert np.all(r["code_moved"][m] == d[m].argmin(1))
        other = d.min(1) - d0
        gaps.extend(d[eligible, cand[eligible]] - d0[eligible])
        nearest.extend(d[eligible].argmin(1) == cand[eligible])
        random_gaps.extend(other[m])
        masks.append((eligible, lose, other))
        shared = np.isin(author, author[c["edited"]]) & (author >= 0)
        print("seed, drag, eligible, shared author, lose old, artificial, overlap", s, drag.sum(),
              eligible.sum(), (shared & eligible).sum(), lose.sum(), m.sum(), (m & eligible).sum())
    print("C2 nearest alternative", sum(nearest), "/", len(nearest))
    print("C2 and artificial quartiles of excess squared distance")
    for g in (gaps, random_gaps):
        print(len(g), np.percentile(g, [25, 50, 75]))
    print("Ratio of medians", np.median(random_gaps)/np.median(gaps))
    return masks, np.percentile(gaps, 75)


def recovery(pairs, masks, q75):
    # Last component indexed by the same video ID across days/seeds.
    by_item = np.zeros((5, 2, len(pairs[0][1]["moved"])), dtype=int)
    by_day = {}
    for k in range(5):
        for s, ((_, r), (eligible, lose, other)) in enumerate(zip(pairs, masks)):
            u, i, x, y = (r[f"{n}_k{k}"] for n in ("user", "item", "N", "M"))
            m = r["moved"][i]
            cold = m & (r["tier"][i] == 0)
            if k in (0, 2, 4) and np.any(cold & (x | y)):
                print("cold k, seed, N and M item counts", k, s,
                      [np.unique(i[cold & arm], return_counts=True) for arm in (x, y)])
            first = take_first(u, i)
            for name, mask in {"moved": m, "others": ~m, "moved-first-in-day": m & first,
                               "others-first-in-day": ~m & first, "moved-small-gap": m & (other[i] <= q75),
                               "intersection": m & eligible[i], "C2 drag N only": eligible[i],
                               "C2 lose N only": lose[i]}.items():
                table = by_day.setdefault(name, np.zeros((5, 5, 2), int))
                table[k, s] = hits(mask, x, y)
            for a, hit in enumerate((x, y)):
                np.add.at(by_item[k, a], i[m & hit], 1)
    for name, table in by_day.items():
        vals = table[:, :, :1] if "N only" in name else table
        print(name, "daily totals", vals.sum(axis=1).tolist(), "k0 by seed", vals[0].tolist())
        if "N only" in name:
            print("N by day and seed", table[:, :, 0].tolist())
    a = by_day["moved"].sum(axis=1)
    b = by_day["others"].sum(axis=1)
    np.testing.assert_array_equal(a, by_item.sum(axis=2))
    for n in (1, 3, 5):
        loss = (a[:n, 0]-a[:n, 1]).sum()
        gain = (b[:n, 1]-b[:n, 0]).sum()
        print(n, "days: moved loss, others gain, ratio, net", loss, gain, gain/loss, gain-loss)
    print("Ratios by seed, one column per seed", by_day["moved"][:, :, 1]/by_day["moved"][:, :, 0])
    ids = np.flatnonzero(np.logical_or.reduce([r["moved"] for _, r in pairs]))
    arr = by_item[:, :, ids]
    rng = np.random.default_rng(123)
    draws = []
    for _ in range(200):
        w = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=100)
        totals = w @ arr.reshape(10, -1).T
        counts = totals.reshape(100, 5, 2)
        counts = np.concatenate([counts, counts.sum(axis=1, keepdims=True)], axis=1)
        assert np.all(counts[:, :, 0] > 0)
        draws.append(counts[:, :, 1] / counts[:, :, 0])
    print("Shared video bootstrap, distinct IDs", len(ids), "days and pooled")
    print(np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0))


if __name__ == "__main__":
    source = json.loads((RESULTS / "source_b.json").read_text(encoding="utf-8"))
    for key in ("n_arrivals", "n_edits", "edit_ever", "noNew_ever", "frozenOld_ever",
                "edit_itemdays", "noNew_itemdays", "edit_lastday", "noNew_lastday"):
        print(key, np.mean([r[key] for r in source]))
    pairs = [(dict(np.load(RESULTS/f"stage_c2/R1_s{s}.npz")),
              dict(np.load(RESULTS/f"recover/s{s}.npz"))) for s in SEEDS]
    c2(pairs)
    masks, q75 = migration(pairs)
    recovery(pairs, masks, q75)
