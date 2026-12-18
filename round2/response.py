"""Single-step, multi-user creator responses on a fixed linear graph model.

run() returns JSON-compatible scalars. Only the original model determines the
strategic directions. The other scorers are counterfactual evaluations of the
same edited embeddings, not new best-response games.
"""
import numpy as np


TAU = 1.0


def _exposure(users, items, seen, offset=None):
    """Stable softmax over unseen items. Offset is in log-probability units."""
    logits = (users @ items.T) / TAU
    if offset is not None:
        logits += offset
    logits[seen] = -np.inf
    logits -= logits.max(axis=1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(axis=1, keepdims=True)
    return logits, prob, prob.mean(axis=0)


def _own_gradient(users, items, W, M, prob):
    """Row i is the derivative of item i's aggregate share w.r.t. input i."""
    user_path = prob * W
    item_path = prob * (M.diagonal() - prob @ M)
    grad = (user_path.sum(axis=0)[:, None] * items
            - user_path.T @ (prob @ items) + item_path.T @ users)
    return grad / (len(users) * TAU)


def _directions(x, grad, seed):
    """Tangent directions on spheres with fixed radii, one row per creator."""
    radii = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(radii == 0):
        raise ValueError("A movable creator has a zero input radius")
    unit = x / radii

    def tangent(z):
        return z - (z * unit).sum(axis=1, keepdims=True) * unit

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 463]))
    rand = tangent(rng.standard_normal(x.shape))
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    projected = tangent(grad)
    norm = np.linalg.norm(projected, axis=1, keepdims=True)
    ties = norm <= 32 * np.finfo(float).eps * np.linalg.norm(grad, axis=1, keepdims=True)
    direction = np.divide(projected, norm, out=rand.copy(), where=~ties)
    # A zero tangent gradient has no distinguished first-order direction.
    return radii * direction, radii * rand, int(ties.sum())


def _gradient_check(F, X, seen, ids, grad, ascent, random):
    """Compare analytic angular derivatives with full unilateral re-propagation."""
    n = len(seen)
    speed = (grad[ids] * ascent).sum(axis=1)
    order = np.argsort(speed)
    step = 1.e-4
    checks = []
    for k, direction in ((order[-1], ascent), (order[len(ids)//2], ascent),
                         (order[-1], random)):
        i = int(ids[k])
        expected = float(grad[i] @ direction[k])
        shares = []
        for angle in (step, -step):
            moved = X.copy()
            moved[n+i] = X[n+i]*np.cos(angle) + direction[k]*np.sin(angle)
            emb = F @ moved
            shares.append(_exposure(emb[:n], emb[n:], seen)[2][i])
        actual = float((shares[0]-shares[1]) / (2*step))
        if not np.isclose(actual, expected, atol=1.e-11, rtol=5.e-6):
            raise ArithmeticError(f"Unilateral gradient mismatch for index {i}: "
                                  f"{actual} vs {expected}")
        checks.append((abs(actual-expected), abs(expected)))
    return {"directions": len(checks), "step_rad": step,
            "max_abs_error": max(error for error, _ in checks),
            "max_abs_derivative": max(value for _, value in checks)}


def _metrics(logits, marginal, target, relevant, eval_ids):
    """Binary ranking metrics on evaluation users. Exposure over all users."""
    idx = np.argsort(-logits[eval_ids], axis=1, kind="stable")[:, :10]
    hits = np.take_along_axis(relevant[eval_ids], idx, axis=1)
    discount = 1 / np.log2(np.arange(2, idx.shape[1]+2))
    counts = relevant[eval_ids].sum(axis=1)
    ideal = np.cumsum(discount)[np.minimum(counts, len(discount))-1]
    active = target > 0
    kl = target[active] @ (np.log(target[active])-np.log(marginal[active]))
    return {"ndcg10": float(np.mean((hits @ discount) / ideal)),
            "recall10": float(np.mean(hits.sum(axis=1) / counts)),
            "kl": max(0., float(kl)), "hhi": float(marginal @ marginal)}


def run(train, test, F, X, seed):
    """Score an unedited state and four joint, one-step changes of item inputs.

    train/test contain ratings, zero when absent. F and X have users first,
    then items. Propagation, eligibility, temperatures and radii are fixed.
    """
    train, test = np.asarray(train), np.asarray(test)
    F, X = np.asarray(F, dtype=np.float64), np.asarray(X, dtype=np.float64)
    n, m = train.shape
    if (test.shape != train.shape or F.shape != (n+m, n+m) or
            X.ndim != 2 or X.shape[0] != n+m or X.shape[1] < 2):
        raise ValueError("Incompatible ratings, propagation or input shapes")
    if not (np.isfinite(F).all() and np.isfinite(X).all()):
        raise ValueError("Non-finite graph model")
    seen = train > 0
    relevant = test >= 4
    eval_ids = np.flatnonzero(relevant.any(axis=1))
    ids = np.flatnonzero((train >= 4).sum(axis=0) >= 5)
    if np.any(seen & (test > 0)) or seen.all(axis=1).any():
        raise ValueError("Overlapping train/test or a user with no candidates")
    if not len(eval_ids) or not len(ids):
        raise ValueError("Empty evaluation set or no movable creators")

    emb = F @ X
    P, V = emb[:n], emb[n:]
    W, M = F[:n, n:], F[n:, n:]
    original = X[n+ids]
    logits, prob, share = _exposure(P, V, seen)
    grad = _own_gradient(P, V, W, M, prob)
    ascent, random, ties = _directions(original, grad[ids], seed)
    checks = _gradient_check(F, X, seen, ids, grad, ascent, random)
    result = {
        "seed": int(seed), "tau": TAU, "n_users": n, "n_eval": len(eval_ids),
        "n_movable": len(ids), "n_zero_tangent": ties, "gradient_check": checks,
        "baseline": _metrics(logits, share, share, relevant, eval_ids), "scenarios": {}
    }
    active = ~seen.all(axis=0)
    for mode, direction in (("strategic", ascent), ("random", random)):
        for degrees in (5, 10):
            angle = np.deg2rad(degrees)
            changed = original*np.cos(angle) + direction*np.sin(angle)
            if not np.allclose(np.linalg.norm(changed, axis=1),
                               np.linalg.norm(original, axis=1), rtol=1.e-10, atol=1.e-12):
                raise ArithmeticError("Item radius changed")
            delta = np.zeros_like(V)
            delta[ids] = changed-original
            direct = V + M.diagonal()[:, None]*delta
            full_p, full_v = P + W@delta, V + M@delta
            log_d, _, q = _exposure(P, direct, seen)
            log_f, _, f = _exposure(full_p, full_v, seen)
            if np.any(q[active] <= 0) or np.any(f[active] <= 0):
                raise ArithmeticError("Underflow on an eligible item")
            offset = np.zeros(m)
            offset[active] = np.log(q[active])-np.log(f[active])
            log_b, _, b = _exposure(full_p, full_v, seen, offset)
            rows = {
                "full": _metrics(log_f, f, q, relevant, eval_ids),
                "direct": _metrics(log_d, q, q, relevant, eval_ids),
                "balanced": _metrics(log_b, b, q, relevant, eval_ids)
            }
            if rows["balanced"]["kl"] > rows["full"]["kl"] + 1.e-12:
                raise ArithmeticError("One-step rebalancing increased KL")
            if not all(np.isfinite(v) for row in rows.values() for v in row.values()):
                raise ArithmeticError("Non-finite metric")
            result["scenarios"][f"{mode}_{degrees}"] = rows
    return result
