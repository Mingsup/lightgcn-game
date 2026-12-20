import json, sys
from collections import defaultdict
import numpy as np

for tag in sys.argv[1:]:
    rows = json.load(open(f"results/stage_b_{tag}.json", encoding="utf-8"))
    g = defaultdict(list)
    for r in rows: g[(r["world"], r["arm"])].append(r)
    print(f"\n=== {tag}  (per event; seeds={len(set(r['seed'] for r in rows))}) ===")
    print("world          arm    | self_ever drag_ever (ratio) [min] | drag_frac | iw d/s | traffic d/s | persist d/s | tail | base_sw")
    for k in sorted(g):
        rs = g[k]; f = lambda x: np.array([r[x] for r in rs], float)
        ratio = f("drag_ever") / f("self_ever")
        print(f"{k[0]:14s} {k[1]:6s} | {f('self_ever').mean():.3f} {f('drag_ever').mean():.3f} ({ratio.mean():.2f}) [{ratio.min():.2f}] | "
              f"{f('drag_ever_frac').mean():.3f} | {f('drag_iw').mean()/f('self_iw').mean():.2f} | "
              f"{f('drag_tr').mean()/f('self_tr').mean():.2f} | {f('drag_persist').mean():.3f}/{f('self_persist').mean():.3f} | "
              f"{np.nanmean(f('tail_bias')):.2f} | {f('base_switch_rate').mean():.4f}")
