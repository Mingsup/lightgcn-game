"""Mechanism checks, not a trained recommender. Standard library only.

Based on Eqs. (11)-(14) of https://arxiv.org/html/2608.21012v1 .
All input vectors are unit vectors. The center update is a weighted mean
with alpha=1. We fix exogenous weights and use no feature/center ties.
"""
from itertools import product
from math import cos, radians, sin


def unit(degrees):
    return cos(radians(degrees)), sin(radians(degrees))


def nearest(x, centers, anchor=None, penalty=0):
    distances = [sum((a-b)**2 for a, b in zip(x, c))
                 + penalty*(k != anchor) for k, c in enumerate(centers)]
    lo, hi = sorted(distances)[:2]
    assert hi-lo > 1e-9, "ambiguous minimizer"
    return distances.index(lo)


def refresh(old, items, weights, previous, lam, use_published=False):
    ref = [nearest(x, old) for x in items]
    centers = []
    for k, center in enumerate(old):
        ids = [j for j, r in enumerate(ref) if r == k]
        total = sum(weights[j] for j in ids)
        centers.append(tuple(sum(items[j][d]*weights[j] for j in ids)/total
                             for d in range(2)) if ids else center)
    q = [nearest(x, centers) for x in items]
    anchor = previous if use_published else ref
    published = [nearest(x, centers, a, lam*w)
                 for x, a, w in zip(items, anchor, weights)]
    assert all(s in (r, z) for s, r, z in zip(published, anchor, q))
    return centers, ref, q, published


def example(edit, use_published, lam):
    # An initial weighted k-means fixed point. Only item 0 may move.
    weights = (5., 1., 1.)
    items = list(map(unit, (0, 44, 90)))
    centers, _, _, previous = refresh([unit(0), unit(90)], items, weights, [], 0.)
    assert previous == [0, 0, 1]
    if edit:
        items[0] = unit(-20)
    trace = []
    for _ in range(3):
        centers, ref, q, s = refresh(centers, items, weights, previous, lam, use_published)
        assert s[0] == 0 and s[2] == 1
        trace.append((previous[1], ref[1], q[1], s[1]))
        previous = s
    return trace


def changes(path):
    return sum(a != b for a, b in zip(path, path[1:]))


def saved_switches(q, s):
    """Removed switches from isolated skipped dates plus the last boundary."""
    d = [a != b for a, b in zip(q, s)]
    saved = int(d[-1])
    for t in range(1, len(q)-1):
        if d[t] and not d[t+1] and q[t] != q[t+1]:
            saved += 1 + (q[t-1] == q[t+1])
    return saved


def transient(lam):
    # Only item 0 persists. Each period adds two new unit vectors for one
    # period. The daily weight state is fixed to 1 for each active item.
    centers = [unit(-30), unit(60)]
    path = [nearest(unit(0), centers)]
    gaps = []
    for a, b in [(-90, 40), (-20, 110), (-20, 80)]:
        items = [unit(0), unit(a), unit(b)]
        centers, ref, q, published = refresh(centers, items, (1., 1., 1.), [], lam)
        assert ref[1:] == [0, 1]
        dist = [sum((x-y)**2 for x, y in zip(items[0], c)) for c in centers]
        gaps.append(dist[ref[0]]-dist[q[0]])
        path.append(published[0])
    return path, gaps


def check_paths():
    # Relax the score model: test every admissible choice of zero or one
    # period of delay for each date, even choices that may not be realized.
    checked = 0
    for q in product(range(3), repeat=7):
        isolated = not any(q[t-1] != q[t] != q[t+1] for t in range(1, len(q)-1))
        for delay in product((0, 1), repeat=len(q)-1):
            s = (q[0],) + tuple(q[t-d] for t, d in enumerate(delay, 1))
            assert changes(s) <= changes(q)
            assert changes(q) - changes(s) == saved_switches(q, s)
            if isolated and q[-1] == q[-2]:
                assert changes(s) == changes(q)
            checked += 1
    return checked


def main():
    stable = example(False, False, 2.)
    instant = example(True, False, 0.)
    lagged = example(True, False, 2.)
    sticky = example(True, True, 2.)
    assert stable == [(0, 0, 0, 0)]*3
    assert instant == [(0, 0, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)]
    assert lagged == [(0, 0, 1, 0), (0, 1, 1, 1), (1, 1, 1, 1)]
    assert [r[-1] for r in sticky] == [0, 0, 0]
    print("Untouched item (previous, ref, nearest, published)")
    for label, rows in (("no edit", stable), ("no penalty", instant),
                        ("Eq. 11 anchor", lagged), ("published anchor", sticky)):
        print(label, rows)
    # A different mechanism: the item's own new feature crosses a fixed
    # partition. With the same centers before and after, both codes agree.
    fixed = [unit(0), unit(90)]
    old, new = unit(44), unit(46)
    ref = nearest(new, fixed)
    assert nearest(old, fixed) == 0
    assert ref == nearest(new, fixed, ref, 1e6) == 1
    print("Own feature change with fixed centers: codebook-only churn 0, live churn 1")
    for lam, expected in [(0., [0, 1, 0, 0]), (.1, [0, 0, 0, 0]), (1., [0, 0, 1, 0])]:
        path, gaps = transient(lam)
        assert path == expected
        print("lambda", lam, "path", path, "switches", changes(path), "gaps", gaps)
    print("Abstract paths checked:", check_paths())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions.")
    main()
