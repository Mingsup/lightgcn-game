"""Exact finite-depth checks and tail identities for parity.md. No dependencies."""
from fractions import Fraction
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from same_item_block import Z  # exact Z[sqrt(2)]


def dot(u, v):
    return sum((x*y for x, y in zip(u, v)), Z())


def check():
    a = Z(0, 1)
    d = a-1
    # Node order U1,A,U2,B,U3,C.  G=2S.
    G = [[Z() for _ in range(6)] for _ in range(6)]
    for j, entry in enumerate((a, Z(1), Z(1), Z(1), a)):
        G[j][j+1] = G[j+1][j] = entry
    I = [[Z(int(i == j)) for j in range(6)] for i in range(6)]
    u, diff = I[0], [x-y for x, y in zip(I[3], I[5])]
    Q16 = [6+a, Z(), Z(-3)-10*a, Z(), 2+15*a, Z()]
    v = [Z(1), a, a, a, a, Z(1)]
    w = [val*(-1)**j for j, val in enumerate(v)]
    assert dot(Q16, v) == dot(Q16, w) == Z(16)
    assert (Z(32**2)-dot(Q16, Q16)).sign() > 0
    h = [Z(8), 4*a, Z(), -2*a, -4*a, Z(-4)]
    g = [Z(4)-2*a, 4*a-4, 2*a, Z(4), Z(2)-4*a, Z(-8)]
    for row, target in ((h, u), (g, diff)):
        assert dot(row, v) == dot(row, w) == Z()
        for j in range(6):
            assert 2*row[j]-dot(row, G[j]) == (
                10*target[j] - dot(target, v)*v[j] - dot(target, w)*w[j])
    assert dot(h, Q16) == Z(-72)
    assert dot(g, Q16) == -128+8*d

    # Rows of 2^K (I+S+...+S^K) computed by recurrence.
    r, t = u, diff
    absent = []
    for K in range(99):
        p, q = dot(r, Q16), dot(t, Q16)
        b, c, m, n = [16*val for val in (r[3], r[5], t[3], t[5])]
        B, D, E = m*p+b*q, n*p+c*q, b*n+c*m
        signs = [(coef*coef-E*E).sign() for coef in (B, D)]
        assert 0 not in signs
        if max(signs) < 0:
            absent.append(K)
        if K >= 24 and K % 2 == 0:
            assert (B-E).sign() > 0 and (D+E).sign() > 0
        r, t = ([s*(2**(K+1))+dot(row, col) for s, col in zip(target, G)]
                for row, target in ((r, u), (t, diff)))
    assert absent == [5, 6, 7] + list(range(23, 99, 2))
    assert 1600*100*Fraction(81, 100)**100 < Fraction(1, 1000)
    print("Exact checks passed. No PNE at K=5,6,7 and odd K=23..97.")
    print("All other K=0..98 unique. Tail identities and error bound verified.")


if __name__ == "__main__":
    check()
