"""Checks for multi.md and multi_traffic.md. Python 3.10+, no dependencies.

Exact rational enclosures certify the root locations in the two-request
example. Direct graph tests are floating-point checks, not non-existence proofs.
"""
from fractions import Fraction as F
from math import cos, cosh, exp, factorial, log, sin, sqrt


def exp_bounds(x):
    assert abs(x) <= 1
    p = sum(x**j / factorial(j) for j in range(19))
    err = 3*abs(x)**19/factorial(19)
    return p-err, p+err


def enclose(m, t, theta, eta=F(1, 3)):
    # Both scalar functions are strictly increasing in R.
    rs = [exp_bounds(2*eta*(t-q)) for q in theta]
    def calc(side):
        r = [ab[side] for ab in rs]
        a = sum(v/(m-1+v) for v in r)/len(r)-F(1, m)
        b = sum(v/(m-2+2*v)-1/(m-1+v) for v in r)/len(r)
        return a, b
    return list(zip(calc(0), calc(1)))


def exact_three():
    theta = (F(1, 16), F(7, 16))
    lo, hi = F(0), F(1, 4)
    for _ in range(44):
        mid = (lo+hi)/2
        a, b = enclose(3, mid, theta)
        if a[1] < 0:
            lo = mid
        elif a[0] > 0:
            hi = mid
        else:
            raise AssertionError("insufficient enclosure")
    factor = 10**12
    lower, upper = lo*factor//1, -(-hi*factor//1)
    assert enclose(3, F(lower, factor), theta)[0][1] < 0
    assert enclose(3, F(upper, factor), theta)[0][0] > 0
    for j, (low, high) in enumerate(((2429, 2430), (2464, 2465))):
        assert enclose(5, F(low, 10000), theta)[j][1] < 0
        assert enclose(5, F(high, 10000), theta)[j][0] > 0
    print(f"m=3: {lower}/{factor} < t_A < {upper}/{factor}, t_B = 1/4 (symmetry)")
    mid = (hi+F(1, 4))/2
    for t, expected in [(F(1, 5), (-1, -1)), (mid, (1, -1)), (F(3, 10), (1, 1))]:
        boxes = enclose(3, t, theta)
        for (left, right), sign in zip(boxes, expected):
            assert left > 0 if sign == 1 else right < 0
        print(f"t={float(t):.9f} A={float(boxes[0][0]):+.9f} B={float(boxes[1][0]):+.9f}")


def roots(m, theta, eta):
    def both(t):
        r = [exp(2*eta*(t-q)) for q in theta]
        return (sum(v/(m-1+v) for v in r)/len(r)-1/m,
                sum(v/(m-2+2*v)-1/(m-1+v) for v in r)/len(r))
    return tuple(bisect(lambda t: both(t)[j]) for j in range(2))


def bisect(func):
    lo, hi = 0., .5
    assert func(lo) < 0 < func(hi)
    for _ in range(48):
        mid = (lo+hi)/2
        if func(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def close(a, b):
    assert abs(a-b) < 2e-12, (a, b)


class History:
    """The unweighted graph in multi.md. Requests are evaluated after masking."""
    def __init__(self, m, theta, eta=1/3):
        self.m, self.theta, self.eta = m, theta, eta
        self.D = len(theta)+m-1
        self.k = 3/8-1/(8*self.D)
        self.tau = self.k / (4*sqrt(self.D)*eta)
        rows, y, items = [], [], m
        self.primary = []
        for i in range(m):
            for q in theta:
                if i == 0:
                    self.primary.append(len(rows))
                rows.extend([(items,), (items, i)])
                y.extend([q/(4*sqrt(self.D)), 0.])
                items += 1
            for j in range(i+1, m):
                rows.append((i, j))
                y.append(0.)
        degree = [sum(i in row for row in rows) for i in range(items)]
        assert degree[:m] == [self.D]*m
        self.graph = [(u, j, 1/sqrt(len(row)*degree[j]))
                      for u, row in enumerate(rows) for j in row]
        self.items, self.users = items, len(rows)
        self.candidates = [tuple(i for i in range(m) if i not in row) for row in rows]
        assert all(len(self.candidates[u]) == m for u in self.primary)
        self.q = [0.]*len(rows)
        # Solve TQ=Y by an iteration with error contraction at most 1/2.
        for _ in range(60):
            p, _ = self.forward(self.q, [0.]*m, .25)
            self.q = [a+2*(z-b) for a, z, b in zip(self.q, y, p)]
        for t in (0., .25, .5):
            p, v = self.forward(self.q, [0.]*m, t)
            for z, y0 in zip(p, y):
                close(z, y0)
            for j in range(m):
                close(v[0], v[j])

    def forward(self, q, x, t):
        x = x+[0.]*(self.items-self.m)
        p, v = [0.]*self.users, [0.]*self.items
        for layer, alpha in enumerate((.25, .5-t, .25, t)):
            p = [a+alpha*b for a, b in zip(p, q)]
            v = [a+alpha*b for a, b in zip(v, x)]
            if layer == 3:
                break
            q1, x1 = [0.]*self.users, [0.]*self.items
            for u, i, w in self.graph:
                q1[u] += w*x[i]
                x1[i] += w*q[u]
            q, x = q1, x1
        return p, v

    def payoffs(self, t, vectors, extra=0.):
        columns = [self.forward(self.q if i == 0 else [0.]*self.users, list(col), t)
                   for i, col in enumerate(zip(*vectors))]
        scores = [0.]*self.m
        for u, candidates in enumerate(self.candidates):
            w = ((1-extra)/len(self.primary) if u in self.primary else
                 extra/(self.users-len(self.primary)))
            if w == 0:
                continue
            assert len(candidates) >= 3
            mass = [exp(sum(p[u]*v[j] for p, v in columns)/self.tau) for j in candidates]
            denom = sum(mass)
            for j, val in zip(candidates, mass):
                scores[j] += w*val/denom
        close(sum(scores), 1.)
        return scores

    def gains(self, t, extra=0.):
        p, n, k = [self.payoffs(t, [(-1.,)]*l+[(1.,)]*(self.m-l), extra)
                   for l in range(3)]
        return n[0]-p[0], k[1]-n[1]

    def check(self):
        a, b = roots(self.m, self.theta, self.eta)
        assert min(self.theta) < a < b < max(self.theta)
        close(self.gains(a)[0], 0)
        close(self.gains(b)[1], 0)
        # Use off-axis strategies to test the full m-term denominator.
        x = [(cos(.91*j+.22), sin(.91*j+.22)) for j in range(self.m)]
        for t in (0., .25, a, (a+b)/2, b, .5):
            pay = self.payoffs(t, x)
            target = [0.]*self.m
            for theta in self.theta:
                mass = [exp(self.eta*((theta+t*x[0][0])*v+t*x[0][1]*z)) for v,z in x]
                for j in range(self.m):
                    target[j] += mass[j]/sum(mass)/len(self.theta)
            for z, y in zip(pay, target):
                close(z, y)
        print(f"m={self.m}, requests={len(self.primary)}, tau={self.tau:.9f}, "
              f"t_A={a:.10f}, t_B={b:.10f}, width={b-a:.10f}")
        if self.m >= 5:
            eps = 1e-6
            live = [bisect(lambda t: self.gains(t, eps)[j]) for j in (0,1)]
            assert live[0] < live[1]
            print(f"  {self.users} active users, min candidates={min(map(len, self.candidates))}, "
                  f"extra mass={eps:g}, flip roots={live[0]:.10f}, {live[1]:.10f}")


def check():
    exact_three()
    for m in (3, 4, 5, 8):
        theta = (1/16, 7/16)
        eta = 1/3
        a, b = roots(m, theta, eta)
        l = cosh(2*eta*3/16)
        closed = .25+log(2*(m-1)/(sqrt((m-2)**2*l*l+4*(m-1))+(m-2)*l))/(2*eta)
        close(a, closed)
        if m == 3:
            close(b, .25)
        History(m, theta, eta).check()
        v = (3/16)**2
        eta = .01
        a, b = roots(m, theta, eta)
        predicted = 2*(m-2)/(m*(m-1))*eta*v
        assert abs((b-a)/predicted-1) < 1e-4
    History(5, (.04, .19, .21, .39)).check()
    print("All checks passed. Extra-mass checks locate flip roots only.")


if __name__ == "__main__":
    check()
