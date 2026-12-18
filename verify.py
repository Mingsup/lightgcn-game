"""Reproduce the finite-depth certificates. Python 3.10+, standard library.

All proof checks use outward-rounded integer intervals. Floating-point
calculations below the reporting divider only illustrate or cross-check them.
Run with python verify.py, or python verify.py --write to save results.
"""
from dataclasses import dataclass
from math import exp, isqrt, sqrt
from pathlib import Path
import random
import sys

SCALE = 10**15


@dataclass(frozen=True)
class I:
    lo: int
    hi: int

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError("reversed interval")

    def __add__(self, other):
        o = box(other)
        return I(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-box(other))

    def __rsub__(self, other):
        return box(other) + (-self)

    def __mul__(self, other):
        o = box(other)
        ends = [a * b for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return I(min(ends) // SCALE, -(-max(ends) // SCALE))

    __rmul__ = __mul__

    def div(self, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("expected a positive integer")
        return I(self.lo // n, -(-self.hi // n))

    def size(self):
        return max(abs(self.lo), abs(self.hi))

    def mid(self):
        return (self.lo + self.hi) / (2 * SCALE)


def box(x):
    if isinstance(x, I):
        return x
    if type(x) is not int:
        raise TypeError("only integers and intervals are allowed")
    return I(x * SCALE, x * SCALE)


def root(n):
    a = isqrt(n * SCALE**2)
    return I(a, a + int(a*a != n * SCALE**2))


def check(test, context):
    if not test:
        raise ArithmeticError(context)


def matmul(a, b):
    return [[sum(x*y for x, y in zip(row, col, strict=True))
             for col in zip(*b)] for row in a]


def identity(n):
    return [[box(int(i == j)) for j in range(n)] for i in range(n)]


def average_filters(graph, last):
    """Uniform F_0,...,F_last directly from a binary incidence matrix."""
    m, n = len(graph), len(graph[0])
    size = m + n
    s = [[box(0)] * size for _ in range(size)]
    for u, row in enumerate(graph):
        for i, edge in enumerate(row):
            if edge:
                degprod = sum(row) * sum(v[i] for v in graph)
                s[u][m+i] = s[m+i][u] = root(degprod).div(degprod)
    power = total = identity(size)
    yield power
    for k in range(1, last+1):
        power = matmul(s, power)
        total = [[x+y for x, y in zip(a, b)] for a, b in zip(total, power)]
        yield [[x.div(k+1) for x in row] for row in total]


G2 = [[1, 0], [1, 1]]
G5 = [[1, 1, 1, 0, 0], [1, 0, 0, 1, 1]]
DELTA = I(3*SCALE//100, 4*SCALE//100)
# 4 sigma'(z) = 1 - tanh(z/2)^2 >= 1 - (z/2)^2 for |z| < 0.4.
SIGMA_PRIME = I(24*SCALE//100, SCALE//4)


def tail_filter(start):
    """Enclose every F_K for K>=start using the +/-1 and +/-1/2 spectra."""
    r = root(2)
    b = [[r.div(2), box(0)], [box(1).div(2), r.div(2)]]
    pu = [[x.div(3) for x in row] for row in [[box(1), r], [r, box(2)]]]
    pi = [row[::-1] for row in pu[::-1]]
    # Even/odd layer counts divided by K+1. Each nonleading geometric
    # sum is bounded by 1/(1-1/4), before division by K+1.
    h = I(0, box(1).div(2*(start+1)).hi)
    rem = I(0, box(4).div(3*(start+1)).hi)
    half = box(1).div(2)

    def block(p, share):
        return [[share*x + rem*(int(i == j)-x) for j, x in enumerate(row)]
                for i, row in enumerate(p)]

    uu, ii = block(pu, half+h), block(pi, half+h)
    ui = matmul(block(pu, half-h), b)
    return [x+y for x, y in zip(uu, ui)] + [list(x)+y for x, y in zip(zip(*ui), ii)]


def control(f, mode):
    out = [row[:] for row in f]
    if mode == 'full':
        return out
    if mode not in ('cut', 'self'):
        raise ValueError(mode)
    for i in range(2, len(f)):
        for j in range(2, len(f)):
            if i != j:
                out[i][j] = box(0)
                if mode == 'self':
                    out[i][i] += f[i][j]
    return out


def coeff(f, delta):
    """Rows are coefficients of 1, e.x, e.y, x.y in each score gap."""
    p, q, r = zip(*[[(row[0]+row[1])*delta, row[2], row[3]] for row in f])
    l, m, n = [v[2]-v[3] for v in (p, q, r)]
    return [(a*l+b*m+c*n, a*m+b*l, a*n+c*l, b*n+c*m)
            for a, b, c in zip(p[:2], q[:2], r[:2])]


def certify(f, case):
    """Only sufficient conditions. The no-PNE cases use guaranteed deviations."""
    rows = coeff(f, DELTA)
    bound = max(sum(x.size() for x in row) for row in rows)
    check(bound*5 < 2*SCALE, ('|g| not below 0.4', bound))

    def slope(index, sign):
        # With the two derivative factors fixed anywhere in their box,
        # this expression is affine in delta. Keep delta common to both users.
        ends = []
        for d in (DELTA.lo, DELTA.hi):
            pair = coeff(f, I(d, d))
            ends.append(sum(SIGMA_PRIME*(row[index]+sign*row[3])
                            for row in pair).div(2))
        return I(min(x.lo for x in ends), max(x.hi for x in ends))

    if case == 'unique':
        # Against the other player at e, the first maximizes and the second
        # minimizes player one's payoff, each strictly preferring e.
        proof = [slope(1, 1).lo, -slope(2, 1).hi]
    elif case in ('opp', 'same'):
        # Factor out the common positive delta before interval evaluation.
        for _, b, d, _ in coeff(f, box(1)):
            check((b+d).lo > 0 and (b-d).lo > 0, 'endpoint monotonicity')
        proof = [-slope(1, 1 if case == 'opp' else -1).hi]
    elif case == 'dominance':
        # x.y<=0: x -> y strictly raises every gap. Otherwise y -> -x
        # strictly lowers every gap. This check does not require tau>=1.
        proof = [e.lo - 2*max(b.size(), d.size()) for _, b, d, e in rows]
    else:
        raise ValueError(case)
    check(min(proof) > 0, (case, proof))
    return min(proof)


def verify_five():
    # One high item of weight sqrt(2), four low items of weight 1.
    a, c, w = root(2), 2*root(3), root(2)+4
    check((c-4).hi < 0 and (a-1).lo > 0, 'five-player nonexistence condition')
    for wi, wj in ((a, box(1)), (box(1), a), (box(1), box(1))):
        check((wi*((w-wj)*(c+w)+wi*(c-w))).lo > 0, 'self-only slope')
    # The K=2 item block has unequal off-diagonal entries in one column.
    f = list(average_filters(G5, 2))[-1]
    check((f[4][3]-f[5][3]).lo > 0, 'non-constant column')
    # At K=80 every player strictly prefers e against four opponents at e
    # in the row-sum-preserving control. Under a unilateral deviation each
    # user-item gap is affine in the cosine with e.
    f = list(average_filters(G5, 80))[-1]
    g = control(f, 'self')
    for i in range(2, 7):
        own = [row[i] for row in g]
        fixed = [sum(row[:i]+row[i+1:]) for row in g]
        for u in range(2):
            for j in range(2, 7):
                if i != j:
                    slope = (fixed[u]*(own[i]-own[j])
                             + own[u]*(fixed[i]-fixed[j]))
                    check(slope.lo > 0, 'K=80 self-control best response')
    return f, g


def five_share(f, sign):
    # All nodes start at e except the first degree-one creator at sign*e.
    vec = [sum(row[:3])+sign*row[3]+sum(row[4:]) for row in f]
    result = box(0)
    for u in vec[:2]:
        denom = box(0)
        for v in vec[2:]:
            gap = u*(v-vec[3])
            check(gap.size() <= 2*SCALE, 'Taylor argument outside [-2,2]')
            # Degree 24, remainder <= exp(2)*2^25/25! < 1e-15.
            approx = box(1)
            for j in range(24, 0, -1):
                approx = 1+(gap*approx).div(j)
            denom += approx + I(-1, 1)
        check(denom.lo > 0, 'denominator')
        result += I(SCALE**2 // denom.hi, -(-SCALE**2 // denom.lo))
    return result.div(2)


def verify_unseen():
    graph = [[1,0,0,0], [1,1,1,0], [0,1,0,1]]
    f = list(average_filters(graph, 2))[-1]
    check(f[0][5] == box(0), 'item 3 must not change user 1')
    gap = f[4][5] - f[6][5]
    check(gap.lo > 0 and (gap-root(2).div(18)).lo <= 0 <=
          (gap-root(2).div(18)).hi, 'unseen pair log odds')
    # A separate path graph. Query user 1 sees only the two strategic
    # candidates at the end of the node order. Fixed vectors have unit norm.
    graph = [[1,1,0,0], [0,0,1,1], [0,1,1,0]]
    fixed = [1,1,1,-1,-1]
    report = ['## Two unseen candidates, one query', '',
              'B, D are signed scalar components along e. Margin = |E| - max(|B|, |D|).', '',
              '| K | model | B | D | E | margin | PNE |',
              '|---|---|---:|---:|---:|---:|---|']
    for k, f in enumerate(average_filters(graph, 9)):
        for cut in ([False, True] if k == 9 else [False]):
            a, b, c = [sum(z*s for z, s in zip(f[0][:-2], fixed)), *f[0][-2:]]
            l = sum((p-q)*s for p, q, s in zip(f[-2][:-2], f[-1][:-2], fixed))
            off = box(0) if cut else f[-2][-1]
            m, n = f[-2][-2]-off, off-f[-1][-1]
            B, D, E = a*m+b*l, a*n+c*l, b*n+c*m
            if cut or k in (5, 7):
                check(max(E.lo, -E.hi) > max(B.size(), D.size()), 'masked no PNE')
                label = 'none'
            else:
                sign = -1 if k in (1, 3) else 1
                check((sign*B + E).lo > 0 and (-sign*D - E).lo > 0,
                      'masked strict saddle')
                label = 'unique (e,e)' if sign > 0 else 'unique (-e,-e)'
            margin = abs(E.mid())-max(abs(B.mid()), abs(D.mid()))
            model = 'cut' if cut else 'full'
            report.append(f'| {k} | {model} | {B.mid():.8f} | {D.mid():.8f} | '
                          f'{E.mid():.8f} | {margin:.8f} | {label} |')
    return report


# Reporting and independent numerical cross-checks. These are not the proof.
def probability(rows, a, b, c):
    return sum(1/(1+exp(-sum(t.mid()*s for t, s in zip(row, (1, a, b, c)))))
               for row in rows)/2


def forward_check(f, rng):
    rows = coeff(f, box(3).div(100))
    for _ in range(12):
        def unit():
            v = [rng.gauss(0, 1) for _ in range(3)]
            length = sqrt(sum(t*t for t in v))
            return [t/length for t in v]
        x, y = unit(), unit()
        out = matmul([[z.mid() for z in row] for row in f],
                     [[.03,0,0], [.03,0,0], x, y])
        def dot(u, v):
            return sum(a*b for a, b in zip(u, v))
        actual = sum(1/(1+exp(dot(u,out[3])-dot(u,out[2]))) for u in out[:2])/2
        check(abs(probability(rows, x[0], y[0], dot(x,y)) - actual) < 1e-12,
              'coefficient expansion disagrees with direct scoring')


def main():
    start = 40
    rng = random.Random(20261217)
    output = ['# Verification log', '',
              'Two creators, equal traffic, all items eligible, uniform layers.',
              'Certified for every delta in [0.03, 0.04], every finite tau >= 1.',
              'Unique means (e,e). None means no pure Nash equilibrium.', '',
              'Illustrative exposure of creator 1 at delta=0.03 and tau=1.',
              'The last four columns give U1 at the indicated sign choices.', '',
              '| K | model | PNE | ++ | -+ | -- | +- |',
              '|---|---|---|---:|---:|---:|---:|']
    margins = []
    for k, f in enumerate(average_filters(G2, start-1)):
        cases = [('full', 'unique' if k in (0,4,5) else 'opp' if k < 4 else 'same')]
        if k in (4,6):
            cases.extend([('cut', 'opp' if k == 4 else 'unique'), ('self', 'opp')])
        for mode, case in cases:
            ff = control(f, mode)
            margins.append(certify(ff, case))
            forward_check(ff, rng)
            if k <= 7:
                rows = coeff(ff, box(3).div(100))
                probs = [probability(rows, x, y, x*y) for x,y in
                         ((1,1), (-1,1), (-1,-1), (1,-1))]
                label = 'unique' if case == 'unique' else 'none'
                output.append(f'| {k} | {mode} | {label} | ' +
                              ' | '.join(f'{p:.8f}' for p in probs) + ' |')
    tail = certify(tail_filter(start), 'dominance')
    full, diag = verify_five()
    initial = five_share(full, 1)
    alternate = five_share(diag, 1)
    check((initial-alternate).lo <= 0 <= (initial-alternate).hi, 'shared baseline')
    flip, flip_diag = five_share(full, -1), five_share(diag, -1)
    check(flip.lo > initial.hi > flip_diag.hi, 'K=80 incentives')
    masked = verify_unseen()
    output += ['', f'Checked K=0,...,{start-1} separately with integer intervals.',
               f'Smallest signed slope certificate (scaled by tau), rounded: {min(margins)/SCALE:.9g}.',
               f'All K >= {start} covered by one spectral enclosure.',
               f'Tail lower bound on E - 2 max(|B|, |D|), rounded: {tail/SCALE:.9g}.',
               'Five-creator limit inequalities and unseen-item consistency check passed.',
               'Cross-checks against direct three-dimensional forward passes passed.', '',
               '## Five creators, K=80 and tau=1', '',
               f'All choose e, first low-degree share = {initial.mid():.8f} in both models.',
               f'After switching to -e in the full model = {flip.mid():.8f}.',
               f'After switching to -e in the self control = {flip_diag.mid():.8f}.',
               'All e is a strict PNE in the self control and is not a PNE in the full model.',
               'These K=80 checks do not exclude other pure equilibria in the full model.',
               '']
    report = '\n'.join(output+masked+[''])
    if '--write' in sys.argv:
        Path(__file__).with_name('results.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
