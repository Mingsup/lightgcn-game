"""Mechanism check for stage C (exploratory, not pre-registered):
does a dragged item's recall change follow the traffic of the code it lands in?"""
import glob, sys
import numpy as np

rule = sys.argv[1] if len(sys.argv) > 1 else "R1"
up_b = up_e = dn_b = dn_e = 0.0
for f in sorted(glob.glob(f"results/stage_c/{rule}_s*.npz")):
    z = np.load(f)
    ed, cb, ce, item = z["edited"], z["code_base"], z["code_edit"], z["item"]
    drag = ~ed & (cb >= 0) & (ce >= 0) & (cb != ce)
    cnt = np.bincount(item, minlength=len(cb)).astype(float)
    tb = np.bincount(cb[cb >= 0], weights=cnt[cb >= 0], minlength=256)
    te = np.bincount(ce[ce >= 0], weights=cnt[ce >= 0], minlength=256)
    hb = np.bincount(item, weights=z["retrain_base_hit"], minlength=len(cb))
    he = np.bincount(item, weights=z["retrain_edit_hit"], minlength=len(cb))
    idx = np.flatnonzero(drag & (cnt > 0))
    up = idx[te[ce[idx]] > tb[cb[idx]]]; dn = idx[te[ce[idx]] <= tb[cb[idx]]]
    up_b += hb[up].sum(); up_e += he[up].sum(); dn_b += hb[dn].sum(); dn_e += he[dn].sum()
    rel = lambda e, b: e / b - 1 if b else float("nan")
    print(f"{f[-10:]}: dragged w/ eval {len(idx)}; to busier code {len(up)} (Δrel {rel(he[up].sum(), hb[up].sum()):+.1%}); "
          f"to quieter code {len(dn)} (Δrel {rel(he[dn].sum(), hb[dn].sum()):+.1%})")
print(f"pooled: to busier code Δrel {up_e/up_b-1:+.1%} (base hits {up_b:.0f}); to quieter code Δrel {dn_e/dn_b-1:+.1%} (base hits {dn_b:.0f})")
