"""Paired full-batch BPR on the GPU, keeping the content encoder fixed.

Run this module directly for a synthetic CPU/GPU check. No data are loaded.
The matrices returned by train_pair are just the learned ID parameters.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from round2 import cuda_train as cu


def _fit_offset(gpu, F, batch, offset, lr=.03, reg=1e-6):
    """Differentiate F @ ID + offset only with respect to ID."""
    x0, users, items, negatives = batch
    rows, count = len(x0), len(users)
    pad = (-rows) % 4  # vectorized loads in round2/prop.ptx
    width = rows + pad
    size = width * 32
    mat = np.pad(F.astype('f', copy=False), ((0, pad), (0, pad)))
    f = gpu.upload(mat)
    back = f if np.array_equal(mat, mat.T) else gpu.upload(mat.T)
    x = gpu.upload(np.pad(x0, ((0, pad), (0, 0))))
    fixed = gpu.upload(np.pad(offset.astype('f'), ((0, pad), (0, 0))))
    du, di, dn = [gpu.upload(t) for t in (users, items, negatives)]
    v, g, dx, ma, mb = [gpu.alloc(size) for _ in range(5)]
    gpu.zero(ma, size)
    gpu.zero(mb, size)
    for t in range(1, len(negatives) + 1):
        gpu.launch("propagate", size, f, x, v, cu.U(width))
        gpu.launch("add_content", size, v, fixed, cu.U(size))
        gpu.zero(g, size)
        neg = cu.Q(dn.value + 4*count*(t-1))
        gpu.launch("bpr", 32*count, v, di, neg, du, g, cu.U(count))
        gpu.launch("propagate", size, back, g, dx, cu.U(width))
        gpu.launch("adam", size, x, dx, ma, mb, cu.U(size),
                   cu.R(1/count), cu.R(reg), cu.R(lr),
                   cu.R(1/(1-.9**t)), cu.R(1/(1-.999**t)))
    result = gpu.array(x, (rows, 32))
    gpu.clear()
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite ID parameters')
    return result


def train_pair(F, train, content, seed, steps=280):
    """Fit raw, early and late variants on exactly the same BPR samples.

    train contains explicit stars with 0 for an unseen pair, F is the fixed
    square propagation operator, and content[i] is rho * H(z_i), width 32.
    """
    n, m = train.shape
    if F.shape != (n+m, n+m) or content.shape != (m, 32) or steps < 1:
        raise ValueError("Bad propagation, content shape or step count")
    if not np.isfinite(content).all() or not np.isfinite(F).all():
        raise ValueError("Non-finite input")
    positive = (train >= 4).any(axis=1)
    if not positive.any() or np.any(positive & (train > 0).all(axis=1)):
        raise ValueError("BPR requires positives and unseen negative candidates")
    batch = cu.sample(train, seed, steps)
    early_offset = F[:, n:] @ content
    late_offset = np.pad(content, ((n, 0), (0, 0)))
    gpu = cu.Device()
    try:
        # cu.fit also loads the bpr and adam kernels reused by _fit_offset.
        raw = cu.fit(gpu, F, batch, (steps,))[0][steps]
        gpu.module(HERE / 'content.ptx', ['add_content'])
        early = _fit_offset(gpu, F, batch, early_offset)
        late = _fit_offset(gpu, F, batch, late_offset)
        return raw, early, late, gpu.name
    finally:
        gpu.close()


def self_test():
    rng = np.random.default_rng(315)
    train = rng.integers(0, 6, (20, 37))
    n, m = train.shape
    size = n+m  # intentionally not a multiple of four
    G = rng.normal(0, .02, (size, size))
    F = G + G.T + .4*np.eye(size)
    content = rng.normal(0, .15, (m, 32))
    # Keep the test fixture away from the Adam epsilon at the first update.
    seed = 37
    raw, early, late, device = train_pair(F, train, content, seed, steps=1)
    x, u, i, neg = cu.sample(train, seed, 1)
    j = neg[0]
    x = x.astype(float)
    print(device)
    for label, result, pred in (
        ("raw", raw, F @ x),
        ("early", early, F @ np.vstack((x[:n], x[n:]+content))),
        ("late", late, F @ x + np.vstack((np.zeros((n, 32)), content))),
    ):
        gap = pred[i]-pred[j]
        w = -1/(1+np.exp((pred[u]*gap).sum(axis=1)))
        g = np.zeros_like(pred)
        np.add.at(g, u, w[:, None]*gap)
        np.add.at(g, i, w[:, None]*pred[u])
        np.add.at(g, j, -w[:, None]*pred[u])
        dx = F.T @ g / len(u) + 1e-6*x
        expected = x - .03*dx/(np.abs(dx)+1e-8)
        print(label, "CPU vs GPU first Adam update max abs error",
              float(np.max(np.abs(result-expected))))
        np.testing.assert_allclose(result, expected, atol=2e-5, rtol=2e-5)
    zero = train_pair(F, train, np.zeros_like(content), seed, steps=4)
    for result in zero[1:3]:
        np.testing.assert_allclose(result, zero[0], atol=2e-5, rtol=2e-5)
    print("Zero-content equivalence passed")


if __name__ == '__main__':
    self_test()
