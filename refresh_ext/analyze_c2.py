"""Analyze the corrected stage C batch (stage_c2.py).
Groups are fixed once from N vs A codes (never re-selected per comparison):
  dragged      unedited, sid1 differs between N and A
  unchanged    unedited, sid1 equal (and, in scheme orig, sid2 equal too)  [= 原计划的“未受影响”组, 改称“两级码未变”]
  unedited     all unedited items
  edited, all
Reports pooled Δrel = sum(Y)/sum(X) - 1 over seeds, user bootstrap (weights shared across seeds) and,
for small groups, a video-cluster bootstrap.  Usage: python analyze_c2.py RULE"""
import glob, sys
import numpy as np

rule = sys.argv[1]
files = sorted(glob.glob(f"results/stage_c2/{rule}_s*.npz"))
NB = 2000
COMPS = [("orig", "N", "A"), ("orig", "N", "Nrep"),
         ("common", "N", "A"), ("common", "H", "A"), ("common", "N", "H"), ("common", "N", "Nrep")]
GROUPS = ("dragged", "unchanged", "unedited", "edited", "all")
rows = {}
nu = ni = 0
print(f"{rule}: seeds {[f[-6:-4] for f in files]}")
for f in files:
    z = np.load(f)
    item, user = z["item"], z["user"]
    ed, cb, ce = z["edited"], z["code_base"], z["code_edit"]
    nu = max(nu, user.max() + 1); ni = max(ni, len(cb))
    drag = ~ed & (cb >= 0) & (ce >= 0) & (cb != ce)
    for scheme, X, Y in COMPS:
        unch = ~ed & (cb == ce)
        if scheme == "orig": unch &= z["sid2_base"] == z["sid2_edit"]
        gm = {"dragged": drag[item], "unchanged": unch[item], "unedited": ~ed[item], "edited": ed[item],
              "all": np.ones(len(item), bool)}
        for var in ("stale", "retrain"):
            for met in ("hit", "ndcg"):
                vx, vy = z[f"{scheme}_{X}_{var}_{met}"], z[f"{scheme}_{Y}_{var}_{met}"]
                for g in GROUPS:
                    m = gm[g]
                    rows.setdefault((scheme, X, Y, var, met, g), []).append(
                        (user[m], item[m], vx[m].astype(float), vy[m].astype(float), (vx[m] != vy[m]).mean() if m.any() else 0))
    print(f"  {f[-10:]}: dragged items {drag.sum()}, with eval rows {len(np.unique(item[drag[item]]))}, "
          f"eval rows dragged {drag[item].sum()}")

rng = np.random.default_rng(0)
WU = rng.multinomial(nu, np.ones(nu) / nu, size=NB).astype(float)
WI = rng.multinomial(ni, np.ones(ni) / ni, size=NB).astype(float)


def ci(lst, W, key):
    Xs = sum(np.bincount(r[key], weights=r[2], minlength=W.shape[1]) for r in lst)
    Ys = sum(np.bincount(r[key], weights=r[3], minlength=W.shape[1]) for r in lst)
    b = (W @ Ys) / (W @ Xs) - 1
    return np.nanpercentile(b, [2.5, 97.5])


print("\nscheme  X->Y      var     met  group     |     X        Y      Δrel   user-boot 95%CI    video-boot 95%CI   flip%  per-seed Δrel")
for (scheme, X, Y, var, met, g), lst in rows.items():
    if met == "ndcg" and g not in ("dragged", "unchanged"): continue
    sx = sum(r[2].sum() for r in lst); sy = sum(r[3].sum() for r in lst)
    d = sy / sx - 1 if sx else np.nan
    lu = ci(lst, WU, 0); lv = ci(lst, WI, 1)
    per = [r[3].sum() / r[2].sum() - 1 if r[2].sum() else np.nan for r in lst]
    flip = np.mean([r[4] for r in lst])
    print(f"{scheme:6s}  {X:>4s}->{Y:<4s} {var:7s} {met:4s} {g:9s} | {sx:8.1f} {sy:8.1f} {d:+7.2%}  "
          f"[{lu[0]:+.1%},{lu[1]:+.1%}]  [{lv[0]:+.1%},{lv[1]:+.1%}]  {flip:5.2%}  " + " ".join(f"{p:+.1%}" for p in per))
