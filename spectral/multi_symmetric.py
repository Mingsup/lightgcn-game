"""Rational certificates for the 3-candidate example in multi_symmetric.md.

All comparisons use exact fractions. Floats are used only to print bounds.
The analytic argument about arbitrary points on the sphere is in the note.
"""
from fractions import Fraction as F
from math import comb, factorial


A = F(1, 10)
B_MIN, B_MAX = F(9, 100), A
C_MAX = F(1, 1024)
C_STAR = C_MAX/2
B_LO = F(940372263, 10**10)
B_HI = F(940372264, 10**10)


def exponential(x):
    """Return an outward rational enclosure of exp(x)."""
    assert isinstance(x, F) and abs(x) <= F(1, 4)
    value = sum(x**j/factorial(j) for j in range(13))
    radius = F(2, 4**13*factorial(13))
    return value - radius, value + radius


def g(x):
    left, right = exponential(-x)
    return 1/(1+2*right), 1/(1+2*left)


def reverse(q, c):
    """At an all-positive profile, this is R(q,c) of Section 4."""
    a, b = g(-2*q+2*c)
    u, v = g(-2*q-2*c)
    return (a+2*u)/3, (b+2*v)/3


def delta2(b, c):
    a, z = reverse(A, c)
    u, v = reverse(-b, c)
    return F(1, 3)-(z+v)/2, F(1, 3)-(a+u)/2


def exposure(q, c, positives, player_positive):
    """Direct m=3 full-catalog softmax averaged over the target r.

    The probability of a positive item increases with the positive/negative
    odds. The probability of a negative item decreases with those odds.
    """
    def prob(p):
        return (p if player_positive else 1)/(positives*p+3-positives)
    low, high = F(0), F(0)
    for sign, count in ((1, positives), (-1, 3-positives)):
        left, right = exponential(2*(q+sign*c))
        pair = prob(left), prob(right)
        low += count*min(pair)/3
        high += count*max(pair)/3
    return low, high


def differences(c):
    """Bound each Delta_h over all b in the root bracket [B_LO, B_HI]."""
    def mean(positives, plus):
        common = exposure(A, c, positives, plus)
        lo = exposure(-B_HI, c, positives, plus)
        hi = exposure(-B_LO, c, positives, plus)
        # Each exposure is monotone in q with sign depending on the player.
        return (common[0]+min(lo[0], hi[0]))/2, (common[1]+max(lo[1], hi[1]))/2
    result = []
    for h in range(3):
        pos = mean(h+1, True)
        neg = mean(h, False)
        result.append((pos[0]-neg[1], pos[1]-neg[0]))
    return result


def check():
    lo = delta2(B_LO, C_STAR)
    hi = delta2(B_HI, C_STAR)
    assert F(114, 10**13) < lo[0] <= lo[1] < F(116, 10**13)
    assert F(-120, 10**13) < hi[0] <= hi[1] < F(-119, 10**13)
    print(f"Critical b in ({float(B_LO):.10f}, {float(B_HI):.10f})")

    # Uniform bounds on b in [.09,.10] and c in [0,1/1024].
    assert exponential(2*(A+C_MAX))[1] < F(5, 4)
    assert exponential(-2*B_MIN)[1] < F(84, 100)
    assert exponential(2*B_MIN)[0] > F(116, 100)
    assert exponential(4*C_MAX)[1] < 2
    p_min, p_max = F(2, 7), F(2, 5)
    mu = p_min*(1-p_min)*((1-2*p_max)*(B_MIN-C_MAX)**2-C_MAX**2)
    transverse = C_MAX*p_max*(1-p_max)
    assert mu > F(323, 10**6) > transverse
    print(f"mu >= {float(mu):.10f}, transverse <= {float(transverse):.10f}")

    # Delta_2(b,c) increases in c. The derivative magnitude is <= 1/2.
    # These sign bounds also certify the existence of the tuned b for
    # every critical c in [0,C_MAX], including N=16384 and t*=1/4.
    assert delta2(B_MIN, F(0))[0] > F(87, 10**5)
    assert delta2(B_MAX, F(0))[1] < -F(147, 10**5)
    assert F(87, 10**5) > C_MAX/2
    gap = F(2, 3)*F(16, 100)**2/(F(5, 4)+2)/(1+2*F(5, 4))
    assert gap > F(15, 10**4) > C_MAX
    # Delta_0 - Delta_2 >= gap - c, while Delta_2 >= -(c* - c)/2
    # for c <= c*. Thus Delta_1 = (Delta_0+Delta_2)/2 is positive.
    assert (gap-C_MAX)/2 > 0

    # Cross-check the direct formula against the uniform proof in the note.
    for c, expected in ((F(0), 3), (C_STAR/2, 3), (C_STAR, 4),
                        (3*C_STAR/2, 1), (C_MAX, 1)):
        bounds = differences(c)
        assert all(left > 0 for left, _ in bounds[:2])
        low, high = bounds[-1]
        if c < C_STAR:
            assert high < 0
            last = -1
        elif c > C_STAR:
            assert low > 0
            last = 1
        else:
            assert low <= 0 <= high
            # Exact equality follows by the root definition of b. An
            # interval including zero would not, on its own, prove equality.
            last = 0
        signs = [1, 1, last]
        allowed = [h for h in range(4) if (h == 0 or signs[h-1] >= 0)
                   and (h == 3 or signs[h] <= 0)]
        count = sum(comb(3, h) for h in allowed)
        assert count == expected
        print(f"c={str(c):>6}  positive counts={allowed}  PNE={count}")
    print("Rational bounds and classification checks passed.")


if __name__ == "__main__":
    check()
