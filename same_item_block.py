"""Exact checks for same_item_block.md. Python 3.10+, no dependencies.

All sign and equality tests are in Z[sqrt(2)]. Floats are only for display.
"""
from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class Z:
    a: int = 0
    b: int = 0

    def __add__(self, other):
        if isinstance(other, int):
            return Z(self.a + other, self.b)
        return Z(self.a + other.a, self.b + other.b)

    __radd__ = __add__

    def __neg__(self):
        return Z(-self.a, -self.b)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        if isinstance(other, int):
            return Z(self.a * other, self.b * other)
        return Z(self.a * other.a + 2 * self.b * other.b,
                 self.a * other.b + self.b * other.a)

    __rmul__ = __mul__

    def sign(self):
        if self.a * self.b >= 0:
            value = self.a + self.b
        else:
            value = self.a * (self.a**2 - 2 * self.b**2)
        return (value > 0) - (value < 0)

    def show(self):
        return self.a + self.b * sqrt(2)


R = [[1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0]]
N = len(R) + len(R[0])


def filter_num(t):
    # Return 384 F(t), directly from powers of 2S. t=2 is used only
    # for polynomial interpolation, outside the path of interest [0,1].
    weights = [2, 2 + 2*t, 2, 2-t, 2, 2-t]
    S = [[Z() for _ in range(N)] for _ in range(N)]
    for u, row in enumerate(R):
        for i, edge in enumerate(row):
            if edge:
                product = sum(row) * sum(r[i] for r in R)
                S[u][3+i] = S[3+i][u] = {2: Z(0, 1), 4: Z(1)}[product]
    power = [[Z(int(i == j)) for j in range(N)] for i in range(N)]
    total = [[Z() for _ in range(N)] for _ in range(N)]
    for k, w in enumerate(weights):
        for i in range(N):
            for j in range(N):
                total[i][j] += power[i][j] * (w * 2**(5-k))
        power = [[sum(x*y for x, y in zip(row, col)) for col in zip(*S)]
                 for row in power]
    return total


def coefficients(F, sign):
    # First user's embedding and the difference of item embeddings 3 and 4.
    # Returns coefficients of <e,x>, <e,y>, <x,y>, scaled by 384^2.
    fixed = [1, 1, 1, sign, sign]
    v = [sum(row[i]*s for i, s in enumerate(fixed)) for row in F]
    p, b, c = v[0], F[0][5], F[0][6]
    q, m, n = v[5]-v[6], F[5][5]-F[6][5], F[5][6]-F[6][6]
    return p*m + b*q, p*n + c*q, b*n + c*m


def check():
    base = filter_num(0)
    item_block = [row[3:] for row in base[3:]]
    for t in (0, 1, 2):
        F = filter_num(t)
        assert [row[3:] for row in F[3:]] == item_block
        b = Z(-5054, 3620) + Z(271, 62)*t
        d = Z(-4252, 3144) + Z(-82, 252)*t
        r = Z(316, -111)*(2-t)
        # The direct expression has degree at most two. Three exact samples
        # establish the displayed affine formulas identically.
        assert coefficients(F, -1) == (-4*b, 4*d, -4*r)
        if t <= 1:
            assert min(b.sign(), (d-b).sign(), r.sign()) > 0
            assert (r-d).sign() == (r-b).sign() == 1-2*t
            print('t =', t, 'b,d,r =', [v.show() for v in (b,d,r)])
    b0, d0, r0 = Z(-5054, 3620), Z(-4252, 3144), Z(632, -222)
    b1, d1, r1 = Z(271, 62), Z(-82, 252), Z(-316, 111)
    for num, den, lower in [(r0-d0, d1-r1, 28554678),
                             (r0-b0, b1-r1, 48790760)]:
        assert den.sign() > 0
        assert (num * 10**8 - den * lower).sign() > 0
        assert (den * (lower + 1) - num * 10**8).sign() > 0
        print('critical ratio:', num, '/', den, '~', num.show()/den.show())
    # Same entire filter and same norms as t=0. Flip the two fixed items.
    B, D, E = coefficients(base, 1)
    assert (B+E).sign() > 0 and (D+E).sign() < 0
    print('positive background B,D,E:', [s.show()/384**2 for s in (B,D,E)])
    print('all exact checks passed')


if __name__ == '__main__':
    check()
