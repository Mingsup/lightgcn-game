"""Analyze stage C per pre-registered rule (阶段C计划.md).
Usage: python analyze_c.py RULE  -> pools results/stage_c/{RULE}_s*.npz"""
import glob, sys
import numpy as np

rule = sys.argv[1]
files = sorted(glob.glob(f"results/stage_c/{rule}_s*.npz"))
rng = np.random.default_rng(0)
NB = 2000
groups = ("dragged", "unaffected", "edited", "sid2_only", "all")
agg = {}  # (variant, metric, group) -> list over seeds of per-user (base, edit, n) arrays
users_all = None
print(f"{rule}: {len(files)} seeds: {[f[-6:-4] for f in files]}")
for f in files:
    z = np.load(f)
    item, user = z["item"], z["user"]
    ed, cb, ce = z["edited"], z["code_base"], z["code_edit"]
    sb, se = z["sid2_base"], z["sid2_edit"]
    drag_item = ~ed & (cb >= 0) & (ce >= 0) & (cb != ce)
    unaff_item = ~ed & (cb == ce) & (sb == se)
    sid2_item = ~ed & (cb == ce) & (sb != se)
    gmask = {"dragged": drag_item[item], "unaffected": unaff_item[item], "edited": ed[item],
             "sid2_only": sid2_item[item], "all": np.ones(len(item), bool)}
    nu = user.max() + 1
    print(f"  {f[-10:]}: eval {len(item)}, items dragged {drag_item.sum()}, sid2-only {sid2_item.sum()}, "
          f"edited {ed.sum()}, eval share dragged {gmask['dragged'].mean():.3%}")
    for var in ("stale", "retrain"):
        for met in ("hit", "ndcg"):
            vb, ve = z[f"{var}_base_{met}"], z[f"{var}_edit_{met}"]
            for g in groups:
                m = gmask[g]
                pb = np.bincount(user[m], weights=vb[m], minlength=nu)
                pe = np.bincount(user[m], weights=ve[m], minlength=nu)
                agg.setdefault((var, met, g), []).append((pb, pe))

nu = max(len(v[0][0]) for v in agg.values())
W = rng.multinomial(nu, np.ones(nu) / nu, size=NB).astype(float)  # user bootstrap weights, shared across seeds
print("\nvariant metric group      | base     edit     Δrel     95% CI            per-seed Δrel")
for (var, met, g), lst in sorted(agg.items()):
    B = sum(np.pad(pb, (0, nu - len(pb))) for pb, _ in lst); E = sum(np.pad(pe, (0, nu - len(pe))) for _, pe in lst)
    d = E.sum() / B.sum() - 1 if B.sum() else np.nan
    bs = (W @ E) / (W @ B) - 1
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    per = [pe.sum() / pb.sum() - 1 if pb.sum() else np.nan for pb, pe in lst]
    print(f"{var:7s} {met:4s} {g:10s} | {B.sum():8.1f} {E.sum():8.1f} {d:+.2%}  [{lo:+.2%}, {hi:+.2%}]  "
          + " ".join(f"{p:+.1%}" for p in per))
