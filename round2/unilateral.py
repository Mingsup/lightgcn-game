"""Compare a single mover, simultaneous moves, and individual withdrawal.

Each player can keep or undo the particular 10 degree move. The comparison
with undoing does not search over alternative spherical moves.
"""
from common import SEEDS, FOLDS, HERE, data, path, matrices, kernel, write, json, np
from response import _own_gradient, _directions, _exposure, TAU
from cuda_train import Device, U


def direct_only(P,V,seen,ids,d,M,p):
    """Identical edits and anchor, updating only one's own final item.

    Closed form because all other logits stay fixed in a unilateral change.
    """
    change=d*M.diagonal()[ids,None]
    ratio=np.exp(P@change.T/TAU)
    p0=p[:,ids]
    ref=p0.mean(0)
    solo=(p0*ratio/(1+p0*(ratio-1))).mean(0)
    edited=V.copy()
    edited[ids]+=change
    p1=_exposure(P,edited,seen)[1][:,ids]
    collective=p1.mean(0)
    undo=(p1/(ratio+(1-ratio)*p1)).mean(0)
    losses=collective<ref
    return dict(solo_gain=int((solo>ref).sum()),above_base=int((collective>ref).sum()),
                below_base=int(losses.sum()),prefer_move=int((collective>undo).sum()),
                lose_prefer_move=int((losses&(collective>undo)).sum()),
                median_relative_vs_base=float(np.median(collective/ref-1)),
                median_relative_vs_undo=float(np.median(collective/undo-1)),
                min_solo_relative=float(np.min(solo/ref-1)),
                min_relative_vs_undo=float(np.min(collective/undo-1)))


def change_one(gpu,P,V,seen,W,M,ids,d,ref):
    """All one-at-a-time own shares with initial P,V and one row d[h] added."""
    n,m=seen.shape
    h=len(ids)
    p=_exposure(P,V,seen)[1]
    w=W[:,ids]
    c=(P@d.T + w*np.sum(d*d,axis=1))/TAU
    v=d@V.T/TAU
    mcols=M[:,ids].T
    args=[gpu.upload(x.astype('f')) for x in (p,w,c,v,mcols)]
    out=gpu.alloc(n*h)
    gpu.launch('ratio',32*n*h,*args,out,U(n*h),U(h),U(m))
    denominator=gpu.array(out,(n,h)).astype(float)
    gpu.clear()
    assert np.all(np.isfinite(denominator)) and np.min(denominator)>0
    shift=w*v[np.arange(h),ids]+c*mcols[np.arange(h),ids]
    own=(p[:,ids]*np.exp(shift)/denominator).mean(0)
    assert np.all(np.isfinite(own)) and np.all(own>0)
    # Reference comparisons include closest cases; all near-ties use CPU float64.
    margin=np.abs(own/ref-1)
    check=np.unique(np.r_[0,h//2,h-1,np.argmin(margin),np.flatnonzero(margin<1.e-5)])
    worst=0.
    for pos in check:
        i=ids[pos]
        exact=_exposure(P+W[:,i,None]*d[pos],V+M[:,i,None]*d[pos],seen)[2][i]
        worst=max(worst,float(abs(own[pos]/exact-1)))
        own[pos]=exact
    assert worst<2.e-6
    return own,dict(checked=len(check),max_relative_error=worst,
                    min_relative_margin=float(np.min(np.abs(own/ref-1))))


def run(gpu,fold):
    tr,te=data(fold)
    k,t=json.loads((HERE/f'extension-{fold}.json').read_text(encoding='utf8'))['light']
    n=len(tr)
    C=kernel(tr)
    F=matrices(C)[k]
    seen=tr>0
    ids=np.flatnonzero((tr>=4).sum(0)>=5)
    W,M=F[:n,n:],F[n:,n:]
    L=W-((k+1)//2)/(k+1)*C
    rows=[]
    for seed in SEEDS:
        X=np.load(path(fold,'extended',k,seed,t),allow_pickle=False).astype(float)
        Y=F@X
        P,V=Y[:n],Y[n:]
        initial=X[n+ids]
        _,p,base=_exposure(P,V,seen)
        grad=_own_gradient(P,V,W,M,p)
        active,_,z=_directions(initial,grad[ids],seed)
        assert z==0
        th=np.deg2rad(10)
        d=(np.cos(th)-1)*initial+np.sin(th)*active
        ref=base[ids]
        solo,check=change_one(gpu,P,V,seen,W,M,ids,d,ref)
        row=dict(fold=fold,seed=seed,movable=len(ids),solo_gain=int((solo>ref).sum()),
                 solo_check=check,median_solo_relative=float(np.median(solo/ref-1)))
        row['direct']=direct_only(P,V,seen,ids,d,M,p)
        V1=V+M[:,ids]@d
        for name,A in [('full',W),('local',L),('freeze',np.zeros_like(W))]:
            P1=P+A[:,ids]@d
            collective=_exposure(P1,V1,seen)[2][ids]
            undo,check=change_one(gpu,P1,V1,seen,A,M,ids,-d,collective)
            losses=collective<ref
            row[name]=dict(above_base=int((collective>ref).sum()),
                           below_base=int(losses.sum()),
                           prefer_move=int((collective>undo).sum()),
                           lose_prefer_move=int((losses&(collective>undo)).sum()),
                           median_relative_vs_base=float(np.median(collective/ref-1)),
                           median_relative_vs_undo=float(np.median(collective/undo-1)),
                           undo_check=check)
            if name=='freeze':
                alone,solo_check=change_one(gpu,P,V,seen,A,M,ids,d,ref)
                row[name].update(solo_gain=int((alone>ref).sum()),solo_check=solo_check)
        rows.append(row)
        print(fold,seed,len(ids),row['solo_gain'],
              [(row[s]['above_base'],row[s]['prefer_move']) for s in ('full','local')],flush=True)
    write(HERE/f'unilateral-{fold}.json',rows)


if __name__=='__main__':
    gpu=Device()
    try:
        gpu.module('unilateral.ptx',['ratio'])
        for fold in FOLDS:
            run(gpu,fold)
    finally:
        gpu.close()
