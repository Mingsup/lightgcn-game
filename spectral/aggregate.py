"""Aggregate margin and explicit finite-temperature diagnostic. NumPy float64.
Positive-edge order and checkpoint selection use training ratings alone.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'round2'))
from common import HERE, FOLDS, SEEDS, data, path, matrices, kernel, np, json, write


def aggregate(F,X,seen,active,check=False):
    n=len(seen)
    X=X.copy()
    radii=np.linalg.norm(X[n+active],axis=1)
    X[n+active]=0.
    base=F@X
    q,h=base[:n],base[n:]
    W=F[:n,n+active]*radii
    M=F[n:,n+active]*radii
    assert np.all(W>=0) and np.all(M>=0)
    count=(~seen).sum(1,keepdims=True)
    mean=(~seen)/count
    G=mean[:,active]  # user masses set to 1, common positive factors cancel
    avgM, avgh=mean@M,mean@h
    d=G*(np.diag(M[active])-avgM)
    gw=G*W
    a=d.T@q+gw.sum(axis=0)[:,None]*h[active]-gw.T@avgh
    C=d.T@W+gw.sum(axis=0)[:,None]*M[active]-gw.T@avgM
    np.fill_diagonal(C,0)
    if check:
        # Direct summation over competitors for one player vs matrix shortcut.
        i=0
        simple_a=np.zeros_like(a[i])
        simple_c=np.zeros_like(C[i])
        for u in np.flatnonzero(G[:,i]):
            rivals=np.flatnonzero(~seen[u])
            D=M[active[i]]-M[rivals]
            simple_a+=(D[:,i].sum()*q[u]+W[u,i]*(h[active[i]]-h[rivals]).sum(axis=0))/len(rivals)**2
            simple_c+=(D[:,i].sum()*W[u]+W[u,i]*D.sum(axis=0))/len(rivals)**2
        simple_c[i]=0
        np.testing.assert_allclose(simple_a,a[i],atol=1.e-12,rtol=1.e-10)
        np.testing.assert_allclose(simple_c,C[i],atol=1.e-12,rtol=1.e-10)
    norm=np.linalg.norm(a,axis=1)
    s=np.abs(C).sum(1)
    diagnostic=dict(max_ratio=float(np.max(s/norm)),num_no_margin=int(np.sum(s>=norm)),
                    creators=len(active),tau_pass=None,max_contraction=None)
    if np.any(2*s>=norm):
        return diagnostic
    # Finite-temperature error upper bounds. See README for derivation.
    r=W.sum(1,keepdims=True)
    z=M.sum(1).max()
    b=M.max(0)
    P=np.linalg.norm(q,axis=1,keepdims=True)+r
    V=(np.linalg.norm(h,axis=1)+M.sum(1)).max()
    S=2*P*V
    D=2*(r*V+P*z)
    U=2*W*V+P*b
    H=2*W*z+r*b
    t=G*(1-1/count)
    for power in range(31):
        tau=2**power
        if np.max(2*S/tau)>500:
            continue
        xi=np.expm1(2*S/tau)
        error=(t*xi*U).sum(0)
        change=(t*(xi*H+2*(1+xi)*D*U/tau)).sum(0)
        if np.all(norm>2*s+error+change):
            diagnostic.update(tau_pass=tau,max_contraction=float(np.max((s+change)/(norm-s-error))))
            break
    return diagnostic


def run(fold):
    tr,_=data(fold)
    positive=(tr>=4).sum(0)
    top=np.argsort(-positive,kind='stable')
    choices=[top[:5],top[:50],top[:200],np.flatnonzero(positive>=5)]
    k,t=json.loads((HERE/f'extension-{fold}.json').read_text(encoding='utf8'))['light']
    assert k==3
    F=matrices(kernel(tr))[k]
    rows=[]
    for seed in SEEDS:
        X=np.load(path(fold,'extended',k,seed,t),allow_pickle=False).astype(float)
        for active in choices:
            report=aggregate(F,X,tr>0,active,check=(fold==1 and seed==17 and len(active)==50))
            rows.append(dict(fold=fold,seed=seed,**report))
        print(fold,seed,[(x['creators'],round(x['max_ratio'],4),x['tau_pass']) for x in rows[-4:]],flush=True)
    return rows


if __name__=='__main__':
    records=[row for f in FOLDS for row in run(f)]
    write(Path(__file__).with_name('aggregate.json'),records)
