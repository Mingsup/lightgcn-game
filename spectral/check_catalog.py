"""Necessary check for the per-comparison margin on stored ML-100K models.

Does not search for a Nash equilibrium. Only uses training data and model files.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'round2'))
from common import HERE, FOLDS, SEEDS, data, path, matrices, kernel, np, json, write


def run(fold):
    training, _ = data(fold)
    n = len(training)
    positive = (training >= 4)
    active = np.flatnonzero(positive.sum(axis=0) >= 5)
    k, steps = json.loads((HERE / f'extension-{fold}.json').read_text(encoding='utf8'))['light']
    assert k == 3
    F = matrices(kernel(training))[k]
    W = F[:n, n:][:, active]
    M = F[n:, n:][:, active]
    # One training-only request, with the most positive edges. For every active
    # candidate choose as rival the lowest-index *other* active candidate.
    u = int(np.argmax(positive.sum(axis=1)))
    cand = np.flatnonzero(training[u, active] == 0)
    assert len(cand) >= 2
    rival = np.full_like(cand, cand[0])
    rival[0] = cand[1]
    ii, jj = active[cand], active[rival]
    rows = []
    for seed in SEEDS:
        X = np.load(path(fold,'extended',k,seed,steps),allow_pickle=False).astype(float)
        radii = np.linalg.norm(X[n+active],axis=1)
        X[n+active] = 0
        base = F @ X
        q, h = base[u], base[n:]
        w = W[u]*radii
        D = (M[ii]-M[jj])*radii
        indices = np.arange(len(cand)),cand
        own = D[indices]
        a = own[:,None]*q + w[cand,None]*(h[ii]-h[jj])
        cross = own[:,None]*w + w[cand,None]*D
        cross[indices] = 0
        norm = np.linalg.norm(a,axis=1)
        spread = np.abs(cross).sum(axis=1)
        fail = norm < spread - 1.e-10
        most = int(np.argmax(spread-norm))
        record = dict(fold=fold, seed=seed, user=u+1, checked=len(cand),failed=int(fail.sum()),
                      creator=int(ii[most]+1), rival=int(jj[most]+1),
                      norm_a=float(norm[most]), cross_sum=float(spread[most]))
        print(record,flush=True)
        rows.append(record)
    return rows


if __name__=='__main__':
    results=[row for f in FOLDS for row in run(f)]
    write(Path(__file__).with_name('catalog.json'),results)
