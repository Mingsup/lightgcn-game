"""Fixed-graph temperature and odd-weight checks for exact.md, sections 5-6.

Standard library, floating point. Verifies the forward model and gain formula.
Global equilibrium classification follows from the analytic proof.
"""
from math import sqrt, tanh
from local_limits import make_graph


def run(m):
    u, items, req, _, edges = make_graph(m, 3)
    degree = 4*(m-1)
    k = 3/8-1/(8*degree)

    def F(b, t, s):
        c = t/(4*sqrt(degree))
        def h(q):
            return (tanh((q+c)*s)+tanh((q-c)*s))/2
        return h(1)-2*h(b)

    lo, hi = 0.25, 0.5
    for _ in range(60):
        b = (lo+hi)/2
        if F(b, 0.25, 1) > 0:
            lo = b
        else:
            hi = b
    assert abs(F(b, 0.25, 1)) < 1e-14

    def forward(q, x, t):
        p, v = [0.]*u, [0.]*items
        for alpha in (0.25, 0.5-t, 0.25, t):
            p = [a+alpha*y for a, y in zip(p, q)]
            v = [a+alpha*y for a, y in zip(v, x)]
            new_q, new_x = [0.]*u, [0.]*items
            for i, j, w in edges:
                new_q[i] += w*x[j]
                new_x[j] += w*q[i]
            q, x = new_q, new_x
        return p, v

    fixed = [0.]*items
    y = [0.]*u
    for i, (index, _, _) in req.items():
        y[i] = (1, -b, -b)[index]
    q = [0.]*u
    for _ in range(60):
        p, _ = forward(q, fixed, 0.25)
        q = [a+2*(r-z) for a, r, z in zip(q, y, p)]
    x = [1.]*m + [0.]*(items-m)
    x[0] = -1.
    gains = []
    for t, tau in [(0.125, k), (0.25, k), (0.375, k), (0.25, k*.9), (0.25, k*1.1)]:
        p0, v0 = forward(q, fixed, t)
        assert max(abs(a-z) for a, z in zip(p0, y)) < 1e-12
        assert max(v0[:m])-min(v0[:m]) < 1e-12
        p, v = forward(q, x, t)
        gain = sum(tanh(p[i]*(v[0]-v[r+j])/(2*tau))
                   for i, (_, r, j) in req.items() if 0 in (r, j))/(2*len(req))
        assert abs(gain + F(b, t, k/tau)/(3*m)) < 1e-12
        gains.append(gain)
    assert gains[0] > 0 > gains[2] and abs(gains[1]) < 1e-12
    assert gains[3] > 0 > gains[4]
    print(f"m={m} requests={len(req)} b={b:.10f} tau*={k:.8f}")
    print("  gains:", " ".join(f"{g:+.9g}" for g in gains))


if __name__ == "__main__":
    for count in (2, 3, 5, 10):
        run(count)
