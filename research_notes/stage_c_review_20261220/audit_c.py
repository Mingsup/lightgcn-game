"""Audit C1 only, using the five saved R1 pairs. No model/data fitting."""
import os
for threadvar in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[threadvar] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "refresh_ext" / "results" / "stage_c"


def sid2(code):
    # Equivalent to stage_c.sid2_for because 4096 divides 2^32.
    taken = {}
    out = np.full_like(code, -1)
    for i in np.flatnonzero(code >= 0):
        used = taken.setdefault(code[i], set())
        slot = (int(i)*2654435761) % 4096
        while slot in used:
            slot = (slot+1) % 4096
        used.add(slot)
        out[i] = slot
    return out


def extract(seed):
    with np.load(RESULTS / f"R1_s{seed}.npz", allow_pickle=False) as f:
        z = dict(f)
    i, u = z["item"], z["user"]
    old, base, edit = z["code36"], z["code_base"], z["code_edit"]
    sb, se = z["sid2_base"], z["sid2_edit"]
    assert np.array_equal(sid2(base), sb) and np.array_equal(sid2(edit), se)
    so = sid2(old)
    assert np.all((base[i] >= 0) & (edit[i] >= 0))
    same_b = (base == old) & (sb == so)
    same_e = (edit == old) & (se == so)
    dragged = (~z["edited"]) & (base != edit)
    edited = z["edited"]
    same = (~edited) & (base == edit) & (sb == se)
    sub = dict(new=old < 0, lost=same_b & ~same_e, restored=same_e & ~same_b,
               both_changed=(old >= 0) & ~same_b & ~same_e)
    assert np.all(sum(m[dragged] for m in sub.values()) == 1)
    fields = dict(item=i, user=u, seed=np.full_like(i, seed), dragged=dragged[i],
                  unchanged=same[i], edited=edited[i], all=np.ones(i.size, bool))
    fields.update({name: mask[i] for name, mask in sub.items()})
    for run in ("stale", "retrain"):
        for arm in ("base", "edit"):
            key = f"{run}_{arm}"
            hit = z[key+"_hit"].astype(int)
            ndcg = z[key+"_ndcg"]
            rank = np.full(i.size, 11)
            found = hit > 0
            rank[found] = np.rint(np.exp2(1/ndcg[found])-1).astype(int)
            assert np.all(rank[found] <= 10) and np.all(rank >= 1)
            np.testing.assert_allclose(ndcg, hit/np.log2(rank+1), rtol=1e-9)
            fields[key+"_hit"] = hit
            fields[key+"_ndcg"] = ndcg
            fields[key+"_rank"] = rank
    if seed == 0:
        a, b = set(np.flatnonzero(base == base[8800])), set(np.flatnonzero(edit == edit[8800]))
        before, after = set(sb[list(a)]), set(se[list(b)])
        print("8800 buckets d36, base, edit", (old[8800], so[8800]),
              (base[8800], sb[8800]), (edit[8800], se[8800]),
              len(a), len(b), "out/in", len(a-b), len(b-a),
              "SID2 out/in", len(before-after), len(after-before))
    return fields


def interval(group_ids, x, y, n, samples):
    # Same cluster gets one shared weight across requests, seeds and arms.
    a = np.bincount(group_ids, weights=x, minlength=n)
    b = np.bincount(group_ids, weights=y, minlength=n)
    rng = np.random.default_rng(0)
    stats = []
    for _ in range(0, samples, 100):
        w = rng.multinomial(n, np.ones(n)/n, size=100).astype(float)
        den = w @ a
        keep = den > 0
        stats.extend((w @ b)[keep]/den[keep]-1)
    return np.round(np.percentile(stats, [2.5, 97.5])*100, 2), samples-len(stats)


def analyze(data, mode, group, metric="hit"):
    mask = data[group]
    x, y = (data[f"{mode}_{a}_{metric}"][mask] for a in ("base", "edit"))
    u, i, s = (data[key][mask] for key in ("user", "item", "seed"))
    ids, inv = np.unique(i, return_inverse=True)
    user_ci = interval(u, x, y, int(data["user"].max()+1), 2000)
    video_ci = interval(inv, x, y, len(ids), 20000)
    print(mode, group, metric, "events / targets", len(x), len(ids),
          "totals", round(x.sum(), 2), round(y.sum(), 2), "relative %",
          round(100*(y.sum()/x.sum()-1), 3), "user & video CI % (invalid draws)",
          user_ci, video_ci)
    if metric != "hit":
        return
    def sums(m):
        return [int(v[m].sum()) for v in (x, y)]
    print("  seeds", [sums(s == j) for j in range(5)])
    delta = np.bincount(inv, weights=y-x)
    top = np.argsort(-np.abs(delta))[:3]
    print("  positive/negative/zero targets", (delta>0).sum(), (delta<0).sum(), (delta==0).sum())
    for j, k in enumerate(top, 1):
        print("  target", ids[k], sums(i == ids[k]), "excluding top", j,
              sums(~np.isin(i, ids[top[:j]])))
        print("    target by seed", [(l, sums((s == l) & (i == ids[k])))
               for l in range(5) if np.any((s == l) & (i == ids[k]))])
    print("  d36 missing", sums(data["new"][mask]), "d36 present", sums(~data["new"][mask]))
    if group == "dragged":
        for cohort in ("new", "lost", "restored", "both_changed"):
            m = data[cohort][mask]
            print(" ", cohort, "events", m.sum(), "hits", sums(m), "seed0", sums(m & (s == 0)))
        for k in (1, 3, 5, 10):
            a, b = [(data[f"{mode}_{arm}_rank"][mask] <= k) for arm in ("base", "edit")]
            print("  cutoff", k, a.sum(), b.sum(), "video 3160", a[i == 3160].sum(), b[i == 3160].sum())


if __name__ == "__main__":
    rows = [extract(j) for j in range(5)]
    for name in ("item", "user"):
        assert all(np.array_equal(row[name], rows[0][name]) for row in rows)
    d = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    for mode in ("retrain", "stale"):
        for group in ("dragged", "edited", "unchanged", "all"):
            analyze(d, mode, group)
            if mode == "retrain" or group == "dragged":
                analyze(d, mode, group, "ndcg")
