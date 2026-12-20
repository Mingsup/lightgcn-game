"""Analyze 去留实验二 (recover_c.py). Recovery ratio r(tier,k) = hits_M / hits_N on moved items, pooled over
seeds; 95% CI by bootstrap over (seed, video) clusters.  Also spillover on unmoved items."""
import glob
import numpy as np

files = sorted(glob.glob("results/recover/s*.npz"))
rng = np.random.default_rng(0)
NB = 2000
TIERS = {0: "冷", 1: "中", 2: "热"}
print(f"seeds: {[f[-6:-4] for f in files]}")
for k in range(5):
    print(f"\nk={k} (评估第 {58 + k} 天，之前持续训练 {k} 天)")
    for t in list(TIERS) + ["unmoved"]:
        hn, hm = [], []
        for si, f in enumerate(files):
            z = np.load(f)
            item = z[f"item_k{k}"]; mv = z["moved"][item]
            m = mv & (z["tier"][item] == t) if t != "unmoved" else ~mv
            keys = si * 100000 + item[m]
            hn.append((keys, z[f"N_k{k}"][m].astype(float))); hm.append((keys, z[f"M_k{k}"][m].astype(float)))
        keys = np.concatenate([a for a, _ in hn]); vn = np.concatenate([b for _, b in hn]); vm = np.concatenate([b for _, b in hm])
        uk, inv = np.unique(keys, return_inverse=True)
        cn = np.bincount(inv, weights=vn, minlength=len(uk)); cm = np.bincount(inv, weights=vm, minlength=len(uk))
        r = cm.sum() / cn.sum() if cn.sum() else np.nan
        Wt = rng.multinomial(len(uk), np.ones(len(uk)) / len(uk), size=NB).astype(float)
        bs = (Wt @ cm) / (Wt @ cn)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        name = TIERS.get(t, "未挪（溢出）")
        print(f"  {name:8s}: rows {len(vn):6d}, videos {len(uk):5d}, hits N {cn.sum():6.0f} M {cm.sum():6.0f}, "
              f"r = {r:.3f}  [{lo:.3f}, {hi:.3f}]")
