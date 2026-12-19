"""Independent float64 checks of the creator simulator, using synthetic data only.

Run from this folder with python -B check_game.py. No training/cache required.
"""
import numpy as np

from game import Game, RADIUS, TOL, LIMIT, project


def check_case(label, W, M, arrays):
    p0, v0, H, seen, active, start = arrays
    cost, step = 0.021, 6.7
    g = Game(p0, v0, W, M, H, seen, active, cost, step)
    n, m = seen.shape
    weights = np.zeros((n, m)) if W is None else W
    mix = np.diag(M) if M.ndim == 1 else M

    def reference(x):
        # Build p and v from scratch, one edit at a time, without Game methods.
        p, v = p0.copy(), v0.copy()
        for i in range(m):
            delta = H.T @ x[i]
            p += np.outer(weights[:, i], delta)
            v += np.outer(mix[:, i], delta)
        s = p @ v.T
        prob = np.zeros_like(s)
        for u in range(n):
            valid = ~seen[u]
            r = s[u, valid]
            prob[u, valid] = np.exp(r - np.logaddexp.reduce(r))
        return p, v, s, prob

    def payoff(x, i):
        prob = reference(x)[3]
        return prob[:, i].mean() - cost * np.dot(x[i], x[i])

    def numeric(x, i):
        h = 1e-5
        ans = np.zeros(x.shape[1])
        for j in range(x.shape[1]):
            hi, lo = x.copy(), x.copy()
            hi[i, j] += h
            lo[i, j] -= h
            ans[j] = (payoff(hi, i) - payoff(lo, i)) / (2*h)
        return ans

    def one_step(x, i):
        row = x[i] + step*numeric(x, i)
        norm = np.linalg.norm(row)
        return row if norm <= RADIUS else row*(RADIUS/norm)

    def feasible(x):
        assert np.all(np.isfinite(x))
        assert np.max(np.linalg.norm(x, axis=1)) <= RADIUS + 1e-13
        assert not x[~active].any()

    x = start.copy()
    p, v, s, prob = g.state(x)
    for got, expected in zip((p, v, s, prob), reference(x)):
        np.testing.assert_allclose(got, expected, rtol=0, atol=2e-14)
    assert np.all(prob[seen] == 0)
    np.testing.assert_allclose(prob.sum(axis=1), 1., rtol=0, atol=1e-14)

    grad = g.gradient(x, p, v, prob)
    finite = np.array([numeric(x, i) for i in range(m)])
    np.testing.assert_allclose(grad, finite, rtol=1e-7, atol=1e-10)
    own = g.own(x, p, v)
    direct = np.empty_like(own)
    for i in range(m):
        undo = x.copy()
        undo[i] = 0
        direct[:, i] = s[:, i] - reference(undo)[2][:, i]
    np.testing.assert_allclose(own, direct, rtol=0, atol=2e-14)

    order = np.random.default_rng(20261221).permutation(np.flatnonzero(active))
    sync, seq = x.copy(), x.copy()
    for i in order:
        sync[i] = one_step(x, i)
        # Recompute the objective independently after each previous actor's step.
        seq[i] = one_step(seq, i)
    sync_test = g.proposed(x, p, v, prob)
    seq_test = g.sweep(x, order)
    np.testing.assert_array_equal(x, start)
    np.testing.assert_allclose(sync_test, sync, rtol=0, atol=1e-9)
    np.testing.assert_allclose(seq_test, seq, rtol=0, atol=1e-9)
    assert np.linalg.norm(sync-seq) > 1e-6, "fixture does not distinguish update order"
    feasible(sync_test)
    feasible(seq_test)

    for seed in (None, 17):
        end, state, trace, converged = g.run(random_seed=seed)
        feasible(end)
        for actual, expected in zip(state, reference(end)):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)
        assert 2 <= len(trace) <= LIMIT
        assert converged == all(row[1] < TOL for row in trace[-2:])
        assert converged or len(trace) == LIMIT
        ref = end.copy()
        for i in order:
            ref[i] = one_step(end, i)
        resid = np.max(np.linalg.norm(end-ref, axis=1))
        np.testing.assert_allclose(trace[-1][1], resid, rtol=0, atol=1e-9)
        if seed is not None:
            repeat, _, repeated_trace, _ = g.run(random_seed=seed)
            np.testing.assert_array_equal(repeat, end)
            assert repeated_trace == trace

    print(f"{label}: max |gradient error|={np.max(np.abs(grad-finite)):.3g}, "
          f"|sweep error|={np.max(np.abs(seq_test-seq)):.3g}, "
          f"|rollback error|={np.max(np.abs(own-direct)):.3g}")


def main():
    assert RADIUS == 0.35
    check = np.array([[0., 0.], [3., 4.], [0.1, 0.]])
    np.testing.assert_allclose(project(check), [[0., 0.], [.21, .28], [.1, 0.]])
    rng = np.random.default_rng(4242)
    users, items, features, width = 7, 9, 4, 6
    p0 = rng.normal(0, .55, (users, width))
    v0 = rng.normal(0, .6, (items, width))
    H = rng.normal(0, .45, (features, width))
    seen = rng.random((users, items)) < .32
    seen[0] = True
    seen[0, 0] = False  # Single-candidate row.
    seen[1] = False
    active = np.array([True, False, True, True, False, True, False, True, True])
    x = rng.normal(0, .045, (items, features))
    x[~active] = 0
    arrays = (p0, v0, H, seen, active, x)
    W = rng.uniform(0, .26, (users, items))
    # An asymmetric matrix also detects accidental transposes in the gradient.
    M = rng.uniform(0, .18, (items, items)) + np.eye(items)*.4
    check_case("B0 full", W, M, arrays)
    check_case("B1 freeze", None, M, arrays)
    check_case("B2 late", None, np.ones(items), arrays)
    check_case("B3 direct", None, M.diagonal(), arrays)
    print("Synthetic game checks passed.")


if __name__ == "__main__":
    main()
