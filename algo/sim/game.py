"""Projected creator updates. x denotes edits in content coordinates."""
from collections import deque
import numpy as np

RADIUS = .35
TOL = 1e-4
LIMIT = 50


def softmax(scores, seen):
    q = scores.copy()
    q[seen] = -np.inf
    q -= q.max(axis=1, keepdims=True)
    np.exp(q, out=q)
    q /= q.sum(axis=1, keepdims=True)
    return q


def project(y):
    return y / np.maximum(1., np.linalg.norm(y, axis=-1, keepdims=True) / RADIUS)


def distance(x, y):
    return float(np.linalg.norm(x-y, axis=1).max())


class Game:
    def __init__(self, p0, v0, W, M, H, seen, active, cost, step):
        self.p0, self.v0, self.W, self.M, self.H = p0, v0, W, M, H
        self.d = M if M.ndim == 1 else M.diagonal()
        self.seen, self.active, self.cost, self.step = seen, active, cost, step
        if seen.all(axis=1).any() or not active.any():
            raise ValueError("Empty user slate or no active item")

    def embeddings(self, x):
        delta = x @ self.H
        p = self.p0.copy() if self.W is None else self.p0 + self.W @ delta
        v = self.v0 + (self.M @ delta if self.M.ndim == 2 else self.d[:, None]*delta)
        return p, v

    def state(self, x):
        p, v = self.embeddings(x)
        scores = p @ v.T
        return p, v, scores, softmax(scores, self.seen)

    def gradient(self, x, p, v, prob):
        """Row i differentiates only payoff i, including softmax competitors."""
        if self.M.ndim == 2:
            part = prob * (self.d - prob @ self.M)
        else:
            part = (prob * (1-prob)) * self.d
        grad = part.T @ p
        if self.W is not None:
            pw = prob * self.W
            grad += pw.sum(axis=0)[:, None]*v - pw.T @ (prob @ v)
        return (grad @ self.H.T) / len(p) - (2*self.cost)*x

    def proposed(self, x, p, v, prob):
        y = project(x + self.step*self.gradient(x, p, v, prob))
        y[~self.active] = 0
        return y

    def sweep(self, x, order):
        """Gauss-Seidel sweep, recompute probabilities after every edit."""
        p, v = self.embeddings(x)
        y = x.copy()
        for i in order:
            prob = softmax(p @ v.T, self.seen)
            mass = prob[:, i]
            avg = prob @ self.M[:, i] if self.M.ndim == 2 else mass*self.d[i]
            grad = (mass * (self.d[i] - avg)) @ p
            if self.W is not None:
                pw = mass * self.W[:, i]
                grad += pw.sum()*v[i] - (pw @ prob) @ v
            direction = (grad @ self.H.T) / len(p) - (2*self.cost)*y[i]
            new = project(y[i] + self.step*direction)
            change = (new - y[i]) @ self.H
            y[i] = new
            if self.W is not None:
                p += self.W[:, i, None] * change
            if self.M.ndim == 2:
                v += self.M[:, i, None] * change
            else:
                v[i] += self.d[i] * change
        return y

    def own(self, x, p, v):
        """s_ui(x) - s_ui(x_i=0,x_-i), at fixed opponents."""
        h = x @ self.H
        diff = (p @ h.T) * self.d
        if self.W is not None:
            diff += self.W * np.sum(h*(v - self.d[:, None]*h), axis=1)
        return diff

    def run(self, random_seed=None):
        x = np.zeros((len(self.v0), len(self.H)), dtype=self.H.dtype)
        state = self.state(x)
        y = self.proposed(x, state[0], state[1], state[3])
        rng = np.random.default_rng(random_seed) if random_seed is not None else None
        actors = np.flatnonzero(self.active)
        history = deque([x], maxlen=5)
        trace = []
        consecutive = 0
        for t in range(1, LIMIT+1):
            new = y if rng is None else self.sweep(x, rng.permutation(actors))
            step = distance(new, x)
            lag = 0
            if step > .001:
                lag = next((k for k in range(2, len(history)+1)
                            if distance(new, history[-k]) < TOL), 0)
            x = new
            history.append(x)
            state = self.state(x)
            y = self.proposed(x, state[0], state[1], state[3])
            resid = distance(y, x)
            if not np.isfinite(resid) or not np.isfinite(step):
                raise FloatingPointError("Nonfinite projected step")
            consecutive = consecutive+1 if resid < TOL else 0
            trace.append((t, resid, step, lag))
            if consecutive >= 2:
                break
        return x, state, trace, consecutive >= 2
