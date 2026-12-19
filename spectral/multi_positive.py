"""Unweighted full-feedback construction in multi_positive.md. Standard library.

Checks the graph, the response of every active request to every creator,
arbitrary non-axial scores, the critical sign and the diameter deviation.
All checks are numerical. The global statements use the proof in the note.
"""
from math import exp, sqrt, dist
from random import Random
from multi import History, close


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


class FullFeedback(History):
    """Use the same forward pass, with a different unweighted graph."""

    def __init__(self, m, extra, bridges=True):
        self.m = m
        self.D = len(extra)*(2*m-1)+int(bridges)*(m-1)
        self.k = 3/8-int(bridges)/(8*self.D)
        self.base = 1/(16*sqrt(self.D))
        self.primary = []
        self.radii = []
        rows, y, items = [], [], m
        for pad in extra:
            r = 2*m-1+pad
            for i in range(m):
                if i == 0:
                    self.primary.append(len(rows))
                    self.radii.append(1/sqrt(r))
                rows.append(tuple(range(items, items+r)))
                y.append(self.base/sqrt(r))
                targets = [i]*(m-1)+list(range(m))
                for offset, j in enumerate(targets):
                    rows.append((items+offset, j))
                    y.append(0.)
                items += r
        if bridges:
            for i in range(m):
                for j in range(i+1, m):
                    rows.append((i, j))
                    y.append(0.)
        self.items = items
        self.users = len(rows)
        self.candidates = [tuple(i for i in range(m) if i not in row) for row in rows]
        assert all(len(self.candidates[i]) == m for i in self.primary)
        deg = [0]*items
        for row in rows:
            for j in row:
                deg[j] += 1
        assert deg[:m] == [self.D]*m
        self.graph = [(i, j, 1/sqrt(len(row)*deg[j]))
                      for i, row in enumerate(rows) for j in row]
        self.q = [0.]*self.users
        for _ in range(60):
            p, _ = self.forward(self.q, [0.]*m, .25)
            self.q = [a+2*(b-z) for a,b,z in zip(self.q, y, p)]
        p, v = self.forward(self.q, [0.]*m, .25)
        close(max(abs(a-b) for a, b in zip(p, y)), 0.)
        close(max(v[:m])-min(v[:m]), 0.)

    def weights(self, t):
        c = t/(4*sqrt(self.D))
        return [self.m*c]+[c]*(self.m-1)

    def direction(self, t, x):
        w = self.weights(t)
        return [self.base*(a == 0)+dot(w, col) for a, col in enumerate(zip(*x))]

    def check_response(self, t):
        for j, w in enumerate(self.weights(t)):
            inp = [float(i == j) for i in range(self.m)]
            p, v = self.forward([0.]*self.users, inp, t)
            for a, u in enumerate(self.primary):
                close(p[u], self.radii[a]*w)
            for i in range(self.m):
                close(v[i], (3/8 if i == j else 3/8-self.k))

    def check_mimic(self, t, x):
        p = self.direction(t, x)
        mass = [0.]*self.m
        pairs = set()
        for ell, u in zip(self.radii, self.primary):
            group = self.candidates[u]
            pairs.update((i,j) for i in group for j in group if i > j)
            terms = [exp(self.k*ell*dot(p, z)/self.tau) if i in group else 0.
                     for i, z in enumerate(x)]
            mass = [a+b/sum(terms)/len(self.radii) for a, b in zip(mass, terms)]
        actual = self.payoffs(t, x)
        for a, b in zip(mass, actual):
            close(a,b)
        _, i, j = max((dist(x[i],x[j]), i, j) for i, j in pairs)
        if dot(p,x[i]) > dot(p,x[j]):
            i,j = j,i
        rivals = {k for pair in pairs if i in pair for k in pair if k != i}
        if abs(dot(p,x[i])-dot(p,x[j])) < 1e-14 and all(
                x[l] == x[j] for l in rivals):
            i,j = j,i
        copy = x[:]
        copy[i] = x[j]
        assert self.payoffs(t,copy)[i] > actual[i]


def check():
    rng = Random(317)
    def unit():
        a = [rng.gauss(0,1) for _ in range(3)]
        return tuple(z/sqrt(dot(a,a)) for z in a)
    for m in (3, 4, 6):
        g = FullFeedback(m, (0,2,7), bridges=m != 4)
        for t in (0., .125, .25, .375, .5):
            g.check_response(t)
        for temp in (.04, .25, 1.):
            g.tau = temp
            for t in (.125, .25, .375):
                for _ in range(3):
                    g.check_mimic(t, [unit() for i in range(m)])
            gains = [g.gains(t)[0] for t in (.125,.25,.375)]
            assert gains[0] < 0 < gains[2]
            close(gains[1],0.)
            # At criticality, a single dissenter is indifferent, but not a PNE.
            # Other creators can gain by imitating that dissenter.
            g.check_mimic(.25,[(-1.,)]+[(1.,)]*(m-1))
            print(f"m={m}, tau={temp:g}, flip gains", *(f"{a:+.9g}" for a in gains))
    # Two disconnected groups of three are still jointly affected by p.
    g = FullFeedback(6, (0, 4))
    for u, group in zip(g.primary, ((0,1,2), (3,4,5))):
        g.candidates[u] = group
    g.tau = .1
    for t in (.125, .25, .375):
        g.check_response(t)
        for _ in range(8):
            g.check_mimic(t, [unit() for i in range(6)])
    gains = [g.gains(t)[0] for t in (.125, .25, .375)]
    assert gains[0] < 0 < gains[2]
    close(gains[1], 0.)
    print("Disjoint triples, flip gains:", *(f"{a:+.9g}" for a in gains))
    print("Direct graphs, all response columns and sampled deviations passed.")


if __name__ == "__main__":
    check()
