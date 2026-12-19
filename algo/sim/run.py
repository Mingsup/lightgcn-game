"""Run the predeclared S0 scenarios. No fitting or hyperparameter search."""
from inputs import CACHE, HERE, FOLDS, SEEDS, load, encoder, plan_hash
from compare import ease
from game import Game, RADIUS
from outcomes import ranking, exposure, utility
from preference import Preference

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
import numpy as np

COSTS = dict(low=.00005, mid=.00025, high=.00125)
METHODS = ("B0", "B1", "B2", "B3")


def markets(tr, fold):
    degree = (tr >= 4).sum(0)
    ok = degree >= 5
    yield "full", np.arange(len(tr)), np.arange(tr.shape[1]), ok
    gen = np.random.default_rng(7000+fold)
    users = np.sort(gen.choice(len(tr), 96, replace=False))
    actors = gen.choice(np.flatnonzero(ok), 64, replace=False)
    pool = np.setdiff1d(np.arange(len(ok)), actors)
    items = np.sort(np.r_[actors, gen.choice(pool, 128, replace=False)])
    yield "panel", users, items, np.isin(items, actors)


def measure(game, state, x, z, b, values):
    prob = state[3]
    assert np.max(np.abs(prob.sum(1)-1)) < 2e-6 and not prob[game.seen].any()
    assert np.linalg.norm(x, axis=1).max() <= RADIUS+1e-6 and not x[~game.active].any()
    return dict(U=utility(prob, values[0]), rff=utility(prob, values[1]),
                **exposure(state[2], prob, game.seen, z+x, z,
                           game.active, game.cost, b))


def simulate(game, baseline, initial_prob, z, vals0, pref, users, b, order):
    x, state, trace, converged = game.run(order)
    vals = pref.values(z+x, users)
    end = measure(game, state, x, z, b, vals)
    own = game.own(x, state[0], state[1])
    visible = (~game.seen) & game.active[None, :]
    up = visible & (own > 0)
    improve = vals[0] > vals0[0]
    # Decompose the change in utility exactly, apart from float rounding.
    realloc = utility(state[3]-initial_prob, vals0[0])
    content = utility(state[3], vals[0]-vals0[0])
    assert abs(end["U"]-baseline["U"]-realloc-content) < 1e-6
    return dict(**end, reallocation=realloc, content=content,
                n_visible=int(visible.sum()), n_score_up=int(up.sum()),
                n_improve=int((visible & improve).sum()),
                n_gaming=int((up & ~improve).sum()),
                budget_share=float(np.mean(np.linalg.norm(x[game.active], axis=1) >= RADIUS-1e-5)),
                rounds=len(trace), converged=converged, cycle=any(t[3] for t in trace),
                residual=trace[-1][1], trace=trace)


def run_pair(fold, seed, tr, va, F, z0, pref, ease_rank):
    plan = plan_hash()
    n, m = tr.shape
    H = encoder()
    content = z0 @ H
    with np.load(CACHE / f"u{fold}_s{seed}.npz", allow_pickle=False) as data:
        assert data["plan"].item() == plan and np.array_equal(content, data["content"])
        gpu = str(data["gpu"].item())
        raw, mf = F @ data["raw"], data["mf"]
        early = F @ data["early"] + F[:, n:] @ content
        late = F @ data["late"]
        late[n:] += content

    def rank(table):
        return ranking(table[:n] @ table[n:].T, tr > 0, va >= 4)

    rank0 = rank(early)
    ranks = dict(raw=rank(raw), MF=rank(mf), EASE=ease_rank,
                 B0=rank0, B1=rank0, B2=rank(late), B3=rank0)
    rows = []
    for market, u, i, active in markets(tr, fold):
        r = m / len(i)
        seen = tr[np.ix_(u, i)] > 0
        W = F[np.ix_(u, n+i)]
        M = F[np.ix_(n+i, n+i)]
        b = np.sqrt((tr[:, i] >= 4).sum(0))
        b /= np.linalg.norm(b)
        z = z0[i]
        vals0 = pref.values(z, u)
        orders = {"sync": None}
        if market == "panel":
            orders["random"] = 8000 + 100*fold + seed
        for name in METHODS:
            table = late if name == "B2" else early
            p0, v0 = table[u], table[n+i]
            w = W if name == "B0" else None
            item = {"B2": np.ones(len(i), dtype="f"), "B3": M.diagonal()}.get(name, M)
            baseline = None
            for tier, c in COSTS.items():
                cost = c*r
                step = .5/(2*cost+.00025*r)
                game = Game(p0, v0, w, item, H, seen, active, cost, step)
                if baseline is None:
                    zero = np.zeros_like(z)
                    initial = game.state(zero)
                    baseline = measure(game, initial, zero, z, b, vals0)
                for order, rng in orders.items():
                    outcome = simulate(game, baseline, initial[3], z, vals0, pref, u, b, rng)
                    rows.append(dict(fold=fold, seed=seed, market=market, order=order,
                                     method=name, tier=tier, cost=cost, step=step,
                                     actors=int(active.sum()), initial=baseline, **outcome))
        print(f"u{fold} s{seed} {market} done", flush=True)
    assert len(rows) == 36 and plan_hash() == plan
    record = dict(fold=fold, seed=seed, gpu=gpu, plan=plan, ranks=ranks, rows=rows,
                  rmse=pref.rmse(z0, va), train_count=int((tr > 0).sum()),
                  valid_count=int((va > 0).sum()), rank_users=int((va >= 4).any(1).sum()))
    path = CACHE / f"u{fold}_s{seed}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def run_fold(fold):
    tr, va, F, z0 = load(fold)
    pref = Preference(tr, z0)
    ease_rank = ranking(ease(tr, 100.), tr > 0, va >= 4)
    for seed in SEEDS:
        run_pair(fold, seed, tr, va, F, z0, pref, ease_rank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--folds", nargs="+", type=int, choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_fold, dict.fromkeys(args.folds)))
    print(f"Completed in {time.perf_counter()-start:.1f}s", flush=True)
