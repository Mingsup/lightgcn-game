"""S0 metrics. Rows are users and columns follow increasing item IDs."""

import numpy as np


def _top10(scores, seen):
    """Return item indices and valid slots, breaking ties by smaller item ID."""
    scores, seen = np.asarray(scores), np.asarray(seen, dtype=bool)
    if scores.ndim != 2 or scores.shape != seen.shape or not scores.size:
        raise ValueError("Expected nonempty [users, items] scores and mask")
    # Work on a copy. A seen item may already have a masked score of -inf.
    x = np.where(seen, -np.inf, scores)
    if not (np.isfinite(x) | seen).all():
        raise ValueError("Nonfinite candidate score")
    k = min(10, x.shape[1])
    if x.shape[1] <= k:
        order = np.argsort(-x, axis=1, kind="stable")
    else:
        # Only sort a short list per row. If a tie crosses the cutoff, recover
        # the correct item IDs by stable sorting those rows in original order.
        short = np.argpartition(-x, k, axis=1)[:, :k+1].copy()
        values = np.take_along_axis(x, short, axis=1)
        idx = np.lexsort((short, -values), axis=1)
        short = np.take_along_axis(short, idx, axis=1)
        order = short[:, :k]
        edge = np.take_along_axis(x, short[:, k-1:], axis=1)
        ties = edge[:, 0] == edge[:, 1]
        if ties.any():
            order[ties] = np.argsort(-x[ties], axis=1, kind="stable")[:, :k]
    return order, ~np.take_along_axis(seen, order, axis=1)


def ranking(scores, seen, truth):
    """Mean binary NDCG@10 and Recall@10 over users with validation positives."""
    scores = np.asarray(scores)
    seen, truth = np.asarray(seen, dtype=bool), np.asarray(truth, dtype=bool)
    if truth.shape != scores.shape or seen.shape != truth.shape or (truth & seen).any():
        raise ValueError("Expected disjoint validation positives and history")
    keep = truth.any(axis=1)
    if not keep.any():
        raise ValueError("No users with validation positives")
    order, valid = _top10(scores[keep], seen[keep])
    truth = truth[keep]
    hit = np.take_along_axis(truth, order, axis=1) & valid
    count = truth.sum(axis=1)
    k = order.shape[1]
    discount = 1.0 / np.log2(np.arange(2, k+2))
    ideal = discount.cumsum()[np.minimum(count, k) - 1]
    return dict(ndcg10=float(np.mean((hit @ discount) / ideal)),
                recall10=float(np.mean(hit.sum(axis=1) / count)))


def _gini(net):
    """Sum |x_i - x_j| over ordered pairs divided by 2 n sum |x_i|.

    This equals ordinary Gini for nonnegative net payoffs, uses the absolute
    scale for signed payoffs, and assigns zero to an all-zero population.
    """
    x = np.sort(net)
    scale = np.abs(x).sum()
    if scale == 0:
        return 0.0
    weights = 2*np.arange(x.size) + 1 - x.size
    return float(max(0.0, (weights @ x) / (x.size * scale)))


def exposure(scores, prob, seen, z, z0, active, cost, b):
    """All-user exposure, active creators' net payoffs, and edit diagnostics.

    prob is the already masked row-normalized exposure matrix. Coverage uses
    the full catalog as denominator. HHI at top 10 uses actual displayed slots
    (no history padding for short lists). Edit energy uses the full item axis.
    """
    active, b = np.asarray(active, dtype=bool), np.asarray(b, dtype=float)
    prob = np.asarray(prob)
    order, valid = _top10(scores, seen)
    if prob.shape != np.shape(scores) or not valid.any(axis=1).all():
        raise ValueError("Expected probabilities and at least one candidate per user")
    n = prob.shape[1]
    if active.shape != (n,) or not active.any() or b.shape != (n,):
        raise ValueError("Expected active creators and a degree vector on all items")
    if np.shape(z) != np.shape(z0) or np.ndim(z) != 2 or np.shape(z)[0] != n:
        raise ValueError("Expected matched [items, features] content matrices")
    counts = np.bincount(order[valid], minlength=n)
    freq = counts / counts.sum()
    mass = prob.mean(axis=0, dtype=np.float64)
    edit = np.subtract(z, z0, dtype=np.float64)
    sq = np.einsum("ij,ij->i", edit, edit)
    energy = sq.sum()
    net = mass[active] - cost * sq[active]
    return dict(hhi=float(mass @ mass), coverage=float(np.mean(counts > 0)),
                top10_hhi=float(freq @ freq), pay_median=float(np.median(net)),
                pay_gini=_gini(net), pay_negative=float(np.mean(net < 0)),
                degree_energy=float(np.sum((b @ edit)**2) / energy) if energy else 0.0,
                edit_sq=float(sq[active].mean()))


def utility(prob, values):
    """Mean over users of exposure-weighted semi-synthetic utility."""
    if np.shape(prob) != np.shape(values) or np.ndim(prob) != 2 or not len(prob):
        raise ValueError("Expected aligned [users, items] exposure and utility matrices")
    return float(np.einsum("ui,ui->", prob, values, dtype=np.float64) / len(prob))
