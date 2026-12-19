"""Numerical cross-check of the m=3, r=2 example in local_limits.md.

Standard library only. The all-orders result and global best responses are
proved in the note, not inferred from these floating-point comparisons.
"""

from math import cos, pi, sin, sqrt, tanh

M, N = 3, 9
D = (M - 1) * (N + 1)
C = 1 / (16 * sqrt(D))
TAU = 3 / 8 - 1 / (8 * D)
TOL = 2e-12


def check(a, b):
    if not abs(a - b) < TOL:
        raise AssertionError((a, b))


def make_graph(m=M, n=N):
    """Users and items have separate zero-based indices."""
    edges, requests = [], {}
    groups = {"leaf": [], "relay": [], "bridge": []}
    users, items = 0, m
    for i in range(m):
        for j in range(i + 1, m):
            groups["bridge"].append(users)
            edges.extend([(users, i), (users, j)])
            users += 1
            for a in range(n):
                for target, rival in ((i, j), (j, i)):
                    groups["leaf"].append(users)
                    groups["relay"].append(users + 1)
                    requests[users] = (a, target, rival)
                    edges.extend([(users, items), (users + 1, items),
                                  (users + 1, target)])
                    users += 2
                    items += 1
    du, di = [0] * users, [0] * items
    for u, i in edges:
        du[u] += 1
        di[i] += 1
        if u in requests and i in requests[u][1:]:
            raise AssertionError("candidate is in the request user's history")
    weights = [(u, i, 1 / sqrt(du[u] * di[i])) for u, i in edges]
    return users, items, requests, groups, weights


USERS, ITEMS, REQUESTS, GROUPS, EDGES = make_graph()


def forward(q, x):
    """One coordinate of the actual four-layer average, using only edges."""
    user, item = q[:], x[:]
    for _ in range(3):
        p, v = [0.] * USERS, [0.] * ITEMS
        for u, i, w in EDGES:
            p[u] += w * x[i]
            v[i] += w * q[u]
        q, x = p, v
        user = [a + b for a, b in zip(user, q)]
        item = [a + b for a, b in zip(item, x)]
    return [a / 4 for a in user], [b / 4 for b in item]


def initial_users(seq):
    y = [0.] * USERS
    for u, (a, _, _) in REQUESTS.items():
        y[u] = seq[a]
    # Richardson iteration for T q = y. Eigenvalues of T lie in [1/4, 1/2].
    q = [0.] * USERS
    for _ in range(60):
        tq, _ = forward(q, [0.] * ITEMS)
        q = [a + 2 * (b - t) for a, b, t in zip(q, y, tq)]
    tq, bias = forward(q, [0.] * ITEMS)
    for a, b in zip(tq, y):
        check(a, b)
    for i in range(M):
        check(bias[i], bias[0])
    return q


def scores(q, angles):
    x = [[f(t) for t in angles] + [0.] * (ITEMS - M) for f in (cos, sin)]
    return [forward(q, x[0]), forward([0.] * USERS, x[1])]


def check_scores(q, seq, angles):
    parts = scores(q, angles)
    for u, (a, i, j) in REQUESTS.items():
        gap = sum(p[u] * (v[i] - v[j]) for p, v in parts) / TAU
        expected = (seq[a] * (cos(angles[i]) - cos(angles[j]))
                    + C * (1 - cos(angles[i] - angles[j])))
        check(gap, expected)


def diagonal_derivatives(q, angle):
    """Gradient and Hessian of each total exposure in the three angles.

    Recover linear response columns by propagating basis vectors. At equal
    angles the logistic derivatives are 1/4 and 0, respectively.
    """
    z, tangent = (cos(angle), sin(angle)), (-sin(angle), cos(angle))
    cols = [forward([0.] * USERS, [float(i == k) for i in range(ITEMS)])
            for k in range(M)]
    parts = scores(q, [angle] * M)
    out = [[0.] * (M + M * M) for _ in range(M)]
    for u, (_, i, j) in REQUESTS.items():
        p = [users[u] for users, _ in parts]
        v = [items[i] - items[j] for _, items in parts]
        check(sum(a * b for a, b in zip(p, v)), 0.)
        w = [users[u] for users, _ in cols]
        b = [items[i] - items[j] for _, items in cols]

        def linear(k, direction):
            return sum(t * (w[k] * dv + b[k] * pu)
                       for t, dv, pu in zip(direction, v, p))

        derivatives = [linear(k, tangent) for k in range(M)]
        for k in range(M):
            for l in range(M):
                h = w[k] * b[l] + w[l] * b[k]
                derivatives.append(h - (linear(k, z) if k == l else 0.))
        for a, derivative in enumerate(derivatives):
            delta = derivative / (4 * TAU * len(REQUESTS))
            out[i][a] += delta
            out[j][a] -= delta
    return [value for row in out for value in row]


def main():
    def h(q):
        return (tanh(q - C) + tanh(q + C)) / 2

    values = [1/8, *[-2/8] * 3, *[3/8] * 3, -4/8]
    b = sum(h(q) for q in values)
    if b <= 0:
        raise AssertionError("third difference has unexpected sign")
    print(f"{USERS} users, {len(REQUESTS)} requests, {ITEMS} items, tau={TAU}")
    outputs = []
    for sign in (1, -1):
        seq = [sign * q for q in values] + [b / 2]
        q = initial_users(seq)
        moments = [sum(q[u] ** k for u in group) / len(group)
                   for group in GROUPS.values() for k in (1, 2)]
        check_scores(q, seq, [-.8, 1.2, 2.5])
        derivatives = [value for angle in (0., .731, 2.1)
                       for value in diagonal_derivatives(q, angle)]
        outputs.append(moments + derivatives)
        f1 = sum(h(t) for t in seq) / N
        check(f1, (h(b / 2) + sign * b) / (1 + 2**3))
        # Direct exposure gain of creator 0 when moving from e to -e.
        parts = scores(q, [pi, 0., 0.])
        gain = 0.
        for u, (_, i, j) in REQUESTS.items():
            if 0 in (i, j):
                gap = sum(p[u] * (v[0] - v[i + j]) for p, v in parts) / TAU
                gain += tanh(gap / 2) / (2 * len(REQUESTS))
        check(gain, -f1 / M)
        if sign * f1 <= 0:
            raise AssertionError("unexpected sign of F(1)")
        print(f"sign={sign:+d}, q*={b/2:.12g}, F(1)={f1:.12g}")
    for a, b in zip(*outputs):
        check(a, b)
    print("Direct propagation, initial moments and sampled derivatives passed.")


if __name__ == "__main__":
    main()
