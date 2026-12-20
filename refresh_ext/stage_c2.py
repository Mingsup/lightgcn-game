"""Stage C, corrected batch (after ChatGPT review 2026-12-20, research_notes/refresh_review_20261220).
Fixes and additions relative to stage_c.py (whose results stay in results/stage_c/ untouched):
  1. Pairing: the torch CPU/CUDA RNG state is saved after pretraining and restored before EVERY arm's
     fine-tune, so dropout masks are identical across arms (stage_c.py set the torch seed once, so the
     second arm saw a different dropout stream).
  2. Identity arm N_rep: fine-tune again with the no-edit codes; any difference from N is pure noise floor.
  3. Scheme "orig": per-arm linear-probing sid2 exactly as pre-registered (arms N, A, N_rep).
     Scheme "common": one sid2 per item shared by every arm and by pretraining, collision-free in every
     arm's sid1 groups, so arms differ ONLY in sid1 (arms N, A, H, N_rep).
     H (diagnostic, uses counterfactual info): edited items take A's sid1, unedited items keep N's sid1.
     A-N = whole effect; A-H = increment from letting unedited items change code given editors' codes;
     H-N = the rest (editors' own moves + history re-encoding of editors).
Usage: python stage_c2.py RULE SEED  -> results/stage_c2/{RULE}_s{SEED}.npz"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, time
from pathlib import Path
import numpy as np
import torch

import stage_c as S

OUT = S.ROOT / "results" / "stage_c2"; OUT.mkdir(parents=True, exist_ok=True)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False


def common_sid2(arrs):
    """one sid2 per item, collision-free inside every (arm, sid1) group of every array in arrs."""
    n = len(arrs[0])
    h = (np.arange(n, dtype=np.uint64) * np.uint64(2654435761) % np.uint64(2 ** 32) % np.uint64(S.M)).astype(np.int64)
    s2 = np.full(n, -1); used = {}
    for i in range(n):
        keys = [(a, int(x[i])) for a, x in enumerate(arrs) if x[i] >= 0]
        if not keys: continue
        c = int(h[i])
        while any(c in used.get(k, ()) for k in keys): c = (c + 1) % S.M
        for k in keys: used.setdefault(k, set()).add(c)
        s2[i] = c
    return s2


def get_rng():
    return torch.get_rng_state(), (torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def set_rng(st):
    torch.set_rng_state(st[0])
    if st[1] is not None: torch.cuda.set_rng_state(st[1])


def main(rule, seed):
    t0 = time.time()
    pb, pe, sched, lam = S.replay(rule, seed)
    c36 = S.ffill_at(pb, S.D_PRE); assert np.array_equal(c36, S.ffill_at(pe, S.D_PRE))
    cb, ce = S.ffill_at(pb, S.D_FT1), S.ffill_at(pe, S.D_FT1)
    edited = np.zeros(len(cb), bool); edited[list(sched)] = True
    ch = np.where(edited, ce, cb)
    u, it, d, start = S.load_positives()
    j_pre = S.examples(d, start, 0, S.D_PRE, c36 >= 0, it)
    j_ft = S.examples(d, start, S.D_FT0, S.D_FT1, (cb >= 0) & (ce >= 0), it)
    j_ev = S.examples(d, start, S.D_EV0, S.D_EV1, (cb >= 0) & (ce >= 0), it)
    rng = np.random.default_rng(seed)
    if len(j_pre) > 2_000_000: j_pre = np.sort(rng.choice(j_pre, 2_000_000, replace=False))
    print(f"replay+load {time.time()-t0:.0f}s lam={lam:.4f} pre {len(j_pre)} ft {len(j_ft)} eval {len(j_ev)}", flush=True)

    s2c = common_sid2([c36, cb, ce, ch])
    schemes = {
        "orig": (S.sid2_for(c36), [("N", cb, S.sid2_for(cb)), ("A", ce, S.sid2_for(ce)), ("Nrep", cb, S.sid2_for(cb))]),
        "common": (s2c, [("N", cb, s2c), ("A", ce, s2c), ("H", ch, s2c), ("Nrep", cb, s2c)]),
    }
    res = {}
    for name, (s2_pre, arms) in schemes.items():
        torch.manual_seed(seed); np.random.seed(seed)
        model = S.GR().to(S.dev)
        lp = S.train(model, j_pre, it, start, c36, s2_pre, epochs=2, lr=1e-3, seed=seed)
        state0 = {k: v.clone() for k, v in model.state_dict().items()}
        rng0 = get_rng()
        print(f"[{name}] pretrained loss {lp:.3f} at {time.time()-t0:.0f}s", flush=True)
        for arm, s1, s2 in arms:
            model.load_state_dict(state0); set_rng(rng0)
            st = S.evaluate(model, j_ev, it, start, s1, s2)
            lf = S.train(model, j_ft, it, start, s1, s2, epochs=1, lr=5e-4, seed=seed + 1000)
            rt = S.evaluate(model, j_ev, it, start, s1, s2)
            for var, (hit, nd) in (("stale", st), ("retrain", rt)):
                res[f"{name}_{arm}_{var}_hit"] = hit; res[f"{name}_{arm}_{var}_ndcg"] = nd
            print(f"[{name}] {arm}: ft loss {lf:.4f} stale R@10 {st[0].mean():.4f} retrain R@10 {rt[0].mean():.4f} "
                  f"at {time.time()-t0:.0f}s", flush=True)
        n1 = res[f"{name}_N_retrain_hit"]; n2 = res[f"{name}_Nrep_retrain_hit"]
        print(f"[{name}] identity check: N vs Nrep retrain hit flips {int((n1 != n2).sum())} / {len(n1)}", flush=True)

    np.savez_compressed(OUT / f"{rule}_s{seed}.npz", user=u[j_ev], item=it[j_ev], edited=edited,
                        code_base=cb, code_edit=ce, code_hyb=ch, code36=c36,
                        sid2_base=S.sid2_for(cb), sid2_edit=S.sid2_for(ce), sid2_common=s2c, **res)
    print("saved", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
