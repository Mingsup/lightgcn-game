import json, sys, numpy as np
from collections import defaultdict
for K in (64, 32, 128):
    rows = json.load(open(f"results/results_K{K}.json", encoding="utf-8"))
    g = defaultdict(list)
    for r in rows:
        g[(r["arm"], r["rate"], r["delta"], r["direction"])].append(r)
    print(f"\n=== K={K} ===  arm rate delta dir | edited self dragged | ratio mean[min,max] | tail_bias | drag_w/pop_w | base_switches")
    for key in sorted(g, key=lambda k: (k[1], k[2], k[3], k[0])):
        rs = g[key]
        f = lambda k: np.array([r[k] for r in rs], float)
        ratio = f("ratio")
        print(f"{key[0]:10s} {key[1]:.2f} {key[2]:.1f} {key[3]:7s} | {f('n_edited').mean():6.1f} {f('self').mean():6.1f} {f('dragged').mean():6.1f} | "
              f"{np.nanmean(ratio):.3f} [{np.nanmin(ratio):.3f},{np.nanmax(ratio):.3f}] | {np.nanmean(f('tail_bias')):.2f} | "
              f"{np.nanmean(f('drag_w_mean')):.2f}/{f('pop_w_mean').mean():.2f} | {f('base_switches').mean():.0f}")
