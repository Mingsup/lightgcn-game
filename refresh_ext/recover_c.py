"""去留实验二: do items moved to a neighbouring code recover under continual (daily) training?
Pre-registered in 去留实验计划.md.  Usage: python recover_c.py SEED -> results/recover/s{SEED}.npz
Arms N (no move) and M (10% of eligible items, stratified by pre-refresh heat, moved to the
nearest OTHER code centroid at day 57).  Same pretrain/fine-tune as stage C, common sid2, RNG restored
per arm.  Streaming: eval day 58 (k=0, stale), then for k=1..4: train 1 epoch on day 57+k, eval day 58+k."""
import sys, time
import numpy as np
import torch

import stage_c as S
import stage_c2 as S2
import pilot_ml100k as P
import stage_b as B

OUT = S.ROOT / "results" / "recover"; OUT.mkdir(parents=True, exist_ok=True)
FRAC = 0.10


def main(seed):
    t0 = time.time()
    pb, _, _, lam = S.replay("R1", seed)
    c36, cb = S.ffill_at(pb, S.D_PRE), S.ffill_at(pb, S.D_FT1)
    u, it, d, start = S.load_positives()
    n = len(cb)
    j_pre = S.examples(d, start, 0, S.D_PRE, c36 >= 0, it)
    j_ft = S.examples(d, start, S.D_FT0, S.D_FT1, cb >= 0, it)
    days = [S.examples(d, start, S.D_EV0 + k, S.D_EV0 + k, cb >= 0, it) for k in range(5)]
    rng = np.random.default_rng([seed, 99])
    if len(j_pre) > 2_000_000: j_pre = np.sort(np.random.default_rng(seed).choice(j_pre, 2_000_000, replace=False))

    # eligibility, heat tiers, treatment
    ev_items = np.unique(np.concatenate([it[j] for j in days]))
    elig = np.zeros(n, bool); elig[ev_items] = True; elig &= cb >= 0
    heat = np.bincount(it[j_ft], minlength=n).astype(float)
    ids = np.flatnonzero(elig)
    rk = np.argsort(np.argsort(heat[ids] + rng.random(len(ids)) * 1e-3))   # random tie-break
    tier = np.full(n, -1); tier[ids] = (3 * rk) // len(ids)                   # 0 cold, 1 mid, 2 hot
    moved = np.zeros(n, bool)
    for t in range(3):
        m = ids[tier[ids] == t]
        moved[rng.choice(m, size=int(round(FRAC * len(m))), replace=False)] = True
    has = cb >= 0
    C = np.zeros((S.K, B.X0.shape[1]))
    for k in range(S.K):
        mk = cb == k
        if mk.any(): C[k] = B.X0[mk].mean(0)
    occupied = np.bincount(cb[has], minlength=S.K) > 0
    D = P.sqd(B.X0, C); D[:, ~occupied] = np.inf
    D[np.arange(n)[has], cb[has]] = np.inf
    cm = cb.copy(); cm[moved] = D[moved].argmin(1)
    s2 = S2.common_sid2([c36, cb, cm])
    print(f"seed {seed}: eligible {len(ids)}, moved {moved.sum()} (per tier {[int((moved & (tier == t)).sum()) for t in range(3)]}), "
          f"heat cuts {[float(np.percentile(heat[ids], q)) for q in (33.3, 66.7)]}, {time.time()-t0:.0f}s", flush=True)

    torch.manual_seed(seed); np.random.seed(seed)
    model = S.GR().to(S.dev)
    S.train(model, j_pre, it, start, c36, s2, epochs=2, lr=1e-3, seed=seed)
    S.train(model, j_ft, it, start, cb, s2, epochs=1, lr=5e-4, seed=seed + 1000)
    state0 = {k: v.clone() for k, v in model.state_dict().items()}; rng0 = S2.get_rng()
    print(f"trained to day 57 at {time.time()-t0:.0f}s", flush=True)

    res = {}
    for arm, s1 in (("N", cb), ("M", cm)):
        model.load_state_dict(state0); S2.set_rng(rng0)
        for k in range(5):
            if k > 0:
                S.train(model, days[k - 1], it, start, s1, s2, epochs=1, lr=5e-4, seed=seed + 2000 + k)
            hit, _ = S.evaluate(model, days[k], it, start, s1, s2)
            res[f"{arm}_k{k}"] = hit
            mv = moved[it[days[k]]]
            print(f"  {arm} k={k}: R@10 all {hit.mean():.4f}, moved {hit[mv].mean():.4f} ({mv.sum()} rows) at {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(OUT / f"s{seed}.npz", moved=moved, tier=tier, heat=heat, code_base=cb, code_moved=cm,
                        **{f"item_k{k}": it[days[k]] for k in range(5)},
                        **{f"user_k{k}": u[days[k]] for k in range(5)}, **res)
    print("saved", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
