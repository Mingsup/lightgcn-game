"""A sufficient-condition gate for one LightGCN scoring request.

All arguments apart from X must be independent of the candidates' directions.
X can vary on the product of spheres of fixed, positive radii.
Only numpy is required.
"""
import numpy as np


def gate(q, H, p, M, r, eps=0.05, *, exact=False, refine=False):
    """Return the largest certified gain in [0,1] under the chosen bound.

    q: fixed user component, H: fixed candidate components (one row each).
    p: candidate weights in the propagated user representation.
    M: candidate submatrix of the item-to-item propagation block.
    r: fixed radii, one per candidate. eps: fraction of the directional
    margin retained. exact=True uses a cubic, tighter worst-case calculation.
    The default uses quadratic time and memory on a short candidate list.
    refine=True computes the exact maximum by pruning with the upper bound.
    """
    q, H, p, M, r = (np.asarray(v, dtype=np.float64) for v in (q,H,p,M,r))
    n = len(r)
    if (q.ndim != 1 or H.shape != (n,len(q)) or p.shape != (n,) or
            M.shape != (n,n) or r.shape != (n,) or n < 2):
        raise ValueError("Inconsistent shapes or fewer than two candidates")
    if (not all(np.isfinite(v).all() for v in (q,H,p,M,r)) or
            not 0 < eps < 1 or np.min(r) <= 0 or np.min(p) < 0 or np.min(M) < 0):
        raise ValueError("Require finite inputs, positive radii, nonnegative weights, and 0<eps<1")
    norm = np.linalg.norm(q)
    if norm <= 1.e-12:
        return 0.0  # all scores equal only at q=0; otherwise drop user feedback
    # Row i, column j gives M_ii - M_ji.
    diag = np.diag(M)
    d = diag[:,None] - M.T
    np.fill_diagonal(d, 1.0)
    if np.min(d) <= 0:
        raise ValueError("Column self weight must strictly dominate other entries")
    bias = H @ (q/norm)
    delta = bias[:,None] - bias[None,:]
    if exact:
        cost = np.zeros((n,n))
        for i in range(n):
            c = d[i,:,None]*p[None,:] + p[i]*(M[i,None,:]-M)
            c[:,i] = 0
            cost[i] = np.abs(c) @ r
    else:
        # Triangle inequality. Omit k=i from both sums: ||x_i||^2 is constant.
        v = M @ r
        remaining = v[:,None] + v[None,:] - (diag[:,None]+M.T)*r[:,None]
        cost = d*(p@r - p*r)[:,None] + p[:,None]*np.maximum(remaining,0)
    risk = (cost - p[:,None]*delta)/d
    np.fill_diagonal(risk,0)
    worst = float(risk.max())
    if refine and not exact and worst > (1-eps)*norm:
        # Maximize the tighter risk. Never materialize a cubic tensor.
        # For a fixed row i, only j with upper risk above the incumbent matter.
        best = (1-eps)*norm
        high = risk.max(axis=1)
        for i in np.argsort(-high):
            if high[i] <= best:
                break
            js = np.flatnonzero(risk[i] > best)
            for start in range(0,len(js),64):
                j = js[start:start+64]
                j = j[risk[i,j]>best]
                if not len(j):
                    continue
                c = d[i,j,None]*p[None,:]+p[i]*(M[i,None,:]-M[j,:])
                c[:,i] = 0
                best = max(best,float(np.max((np.abs(c)@r-p[i]*delta[i,j])/d[i,j])))
        worst = best
    return 1.0 if worst <= (1-eps)*norm else (1-eps)*norm/worst


def scores(q, H, p, M, X, gain):
    return (H+M@X) @ (q+gain*(p@X))


def self_test():
    # Two unit vectors. The unmodified game has no pure equilibrium.
    q = np.array([.25,0.])
    p = np.array([.75,.25])
    M = np.array([[.75,.25],[.25,.75]])
    H = np.zeros((2,2))
    r = np.ones(2)
    tight = gate(q,H,p,M,r,exact=True)
    fast = gate(q,H,p,M,r)
    assert abs(tight-.475) < 1e-12 and 0 < fast <= tight
    rng = np.random.default_rng(27)
    for n in [2,3,5,12]:
        for _ in range(30):
            M = .35*np.eye(n) + rng.random((n,n))*.05
            p = rng.uniform(.0,.1,n)
            r = rng.uniform(.2,2,n)
            q = rng.normal(size=4)*.15
            H = rng.normal(size=(n,4))
            gains = [gate(q,H,p,M,r,exact=z) for z in (False, True)]
            assert abs(gains[1]-gate(q,H,p,M,r,refine=True)) < 1e-11
            assert 0 < gains[0] <= gains[1]+1e-12 <= 1+1e-12
            unit = q/np.linalg.norm(q)
            for i in range(n):
                for j in range(n):
                    if i==j:
                        continue
                    # Independent minimizer of the directional coefficient.
                    dif = M[i]-M[j]
                    c = dif[i]*p+p[i]*dif
                    X = -np.sign(c)[:,None]*r[:,None]*unit
                    X[i] = 0
                    X[np.linalg.norm(X,axis=1)==0] = r[np.linalg.norm(X,axis=1)==0,None]*unit
                    for gain in gains:
                        X[i] = r[i]*unit
                        up = scores(q,H,p,M,X,gain)
                        X[i] = -r[i]*unit
                        down = scores(q,H,p,M,X,gain)
                        diff = ((up[i]-up[j])-(down[i]-down[j]))/(2*r[i])
                        assert diff >= .05*dif[i]*np.linalg.norm(q)-1e-11
    print('two-player tight %.6f, conservative %.6f; 120 synthetic cases passed' % (tight,fast))


if __name__ == '__main__':
    self_test()
