"""Frozen semi-synthetic rating proxies. No recommender scores or test labels."""

import numpy as np


class Preference:
    """Fit per-user ridge slopes on training ratings with fixed shrunk means."""

    def __init__(self, tr, z0):
        tr = np.asarray(tr, dtype=np.float64)
        z0 = np.asarray(z0, dtype=np.float64)
        if tr.ndim != 2 or z0.ndim != 2 or tr.shape[1] != z0.shape[0]:
            raise ValueError("Expected [users,items] ratings and [items,features] content")
        self.shape = tr.shape
        observed = tr > 0
        if not observed.any():
            raise ValueError("Training requires at least one rating")
        counts = observed.sum(axis=1)
        global_mean = tr[observed].mean()
        self.mean = (tr.sum(axis=1) + 10 * global_mean) / (counts + 10)
        rng = np.random.default_rng(20261220)
        self.G = rng.standard_normal((z0.shape[1], 64))
        self.offset = rng.uniform(0, 2*np.pi, 64)
        self.linear = self._fit(z0, tr, observed)
        self.rff = self._fit(self._features(z0), tr, observed)

    def _features(self, z):
        return np.sqrt(2/64) * np.cos(z @ self.G + self.offset)

    def _fit(self, features, tr, observed):
        reg = 2.0 * np.eye(features.shape[1])
        slopes = np.zeros((tr.shape[0], features.shape[1]))
        for u, mask in enumerate(observed):
            if mask.any():
                x = features[mask]
                residual = tr[u, mask] - self.mean[u]
                slopes[u] = np.linalg.solve(x.T @ x + reg, x.T @ residual)
        return slopes

    def values(self, z, users):
        """Two float32 [selected users, supplied items] rating matrices."""
        z = np.asarray(z, dtype=np.float64)
        users = np.asarray(users)
        if z.ndim != 2 or z.shape[1] != self.G.shape[0] or users.ndim != 1:
            raise ValueError("Expected item content and a vector of original user indices")
        base = self.mean[users, None]

        def predict(slopes, features):
            raw = base + slopes[users] @ features.T
            return np.clip(raw, 1., 5., out=raw).astype(np.float32)

        return predict(self.linear, z), predict(self.rff, self._features(z))

    def rmse(self, z0, va):
        """Rating-level RMSE on all nonzero inner validation entries."""
        va = np.asarray(va)
        if va.shape != self.shape or len(z0) != self.shape[1]:
            raise ValueError("Use full validation and original content matrices")
        u, i = np.nonzero(va > 0)
        if not u.size:
            raise ValueError("No validation ratings")
        target = va[u, i].astype(np.float64)
        linear, rff = self.values(z0, np.arange(len(va)))

        def error(pred):
            return float(np.sqrt(np.mean((pred - target)**2)))

        return dict(mean=error(self.mean[u]), linear=error(linear[u, i]),
                    rff=error(rff[u, i]))


def _self_test():
    # Check against augmented least squares rather than the normal equations.
    tr = np.array([[5, 0, 2, 1], [0, 0, 0, 0], [0, 4, 4, 0]], dtype=np.int8)
    va = np.array([[0, 2, 0, 0], [1, 4, 0, 0], [0, 0, 0, 5]], dtype=np.int8)
    z = np.random.default_rng(5).normal(size=(4, 24))
    model = Preference(tr, z)
    base = np.array([(8+32)/13, 3.2, (8+32)/12])
    np.testing.assert_allclose(model.mean, base)
    rng = np.random.default_rng(20261220)
    g = rng.standard_normal((24, 64))
    offset = rng.uniform(0, 2*np.pi, 64)
    users = np.array([2, 0, 1])
    changed = z[[3, 0]].copy() * 5000
    pred = model.values(changed, users)
    for k, transform in enumerate((lambda a: a,
                                   lambda a: np.cos(a @ g + offset) / np.sqrt(32))):
        assert pred[k].shape == (3, 2) and pred[k].dtype == np.float32
        for row, u in enumerate(users):
            x = transform(z[tr[u] > 0])
            y = tr[u, tr[u] > 0] - base[u]
            dim = x.shape[1]
            coef = np.linalg.lstsq(np.vstack((x, np.sqrt(2)*np.eye(dim))),
                                   np.r_[y, np.zeros(dim)], rcond=None)[0]
            expected = np.clip(base[u] + transform(changed) @ coef, 1., 5.)
            np.testing.assert_allclose(pred[k][row], expected, rtol=1e-6)
    assert np.any((pred[0] == 1.) | (pred[0] == 5.))
    refs = [base[:, None].repeat(4, axis=1), *model.values(z, np.arange(3))]
    for metric, mat in zip(("mean", "linear", "rff"), refs):
        rmse = model.rmse(z, va)[metric]
        np.testing.assert_allclose(rmse, np.linalg.norm((mat.astype(float)-va)[va>0])/2)
    print("Synthetic ridge, Fourier, cold-start, editing and RMSE checks passed.")


if __name__ == "__main__":
    _self_test()
