"""Floating-point illustration for exact.md, section 3 (Python 3.10+, stdlib).

On S^1 the complex Fourier basis -n,...,n spans the complexification of
the real polynomial space. At (e,e) the gain is even, so its matrix is real
symmetric Toeplitz. This checks a single profile, not the outer minimum.
"""
from math import cos, pi, sqrt, tanh

C = 1 / 32


def H(q, s):
    return (tanh((q + C)*s) + tanh((q - C)*s))/2


def gain(b, s):
    return (2*H(b, s) - H(1, s))/6


def boundary():
    lo, hi = C, 0.5
    for _ in range(60):
        mid = (lo+hi)/2
        if gain(mid, 1) < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def fourier(b, max_n, samples):
    data = [(2*pi*k/samples, gain(b, (1-cos(2*pi*k/samples))/2))
            for k in range(samples)]
    return [sum(g*cos(j*theta) for theta, g in data)/samples
            for j in range(2*max_n+1)]


def shifted_positive_definite(coeff, size, t):
    # Cholesky test for tI-H. A failed pivot implies t <= lambda_max.
    rows = []
    for i in range(size):
        row = []
        for j in range(i):
            row.append((-coeff[i-j] - sum(a*b for a, b in zip(row, rows[j])))
                       / rows[j][j])
        pivot = t - coeff[0] - sum(x*x for x in row)
        if pivot <= 0:
            return False
        rows.append(row + [sqrt(pivot)])
    return True


def largest(coeff, n):
    lo, hi = -1.0, 1.0
    for _ in range(40):
        mid = (lo+hi)/2
        if shifted_positive_definite(coeff, 2*n+1, mid):
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def check():
    b0 = boundary()
    b = b0+0.005
    assert C < b0 < b < 0.5 and abs(gain(b0, 1)) < 1e-14
    assert gain(b, 1) > 0
    print(f"b*={b0:.10f}, b={b:.10f}, gain at -e={gain(b,1):.10f}")
    levels = [0, 1, 2, 4, 8, 12, 16, 24]
    coeff = fourier(b, max(levels), 2048)
    check_coeff = fourier(b, max(levels), 4096)
    assert max(abs(a-c) for a, c in zip(coeff, check_coeff)) < 1e-13
    # H_q'(s) > 0 for q>c, H_q''(s)<0 for s>0. The theorem needs
    # only the gain at -e. We also check the error against a dense grid.
    sampled_max = max(gain(b, k/10000) for k in range(10001))
    bound = sum((a+a*a)/4 for a in (1+C, b+C, b+C))/3
    values = []
    print(" n   lambda_max       error bound")
    for n in levels:
        val = largest(coeff, n)
        eta = 1-cos(pi/(2*n+2))
        assert sampled_max <= val + eta*bound + 1e-12
        if values:
            assert val >= values[-1] - 1e-11
        values.append(val)
        print(f"{n:2}   {val:+.10f}   {eta*bound:.10f}")
    assert values[2] < 0 < values[-1]


if __name__ == "__main__":
    check()
