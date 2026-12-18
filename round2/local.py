"""Preserve unilateral own exposure at the reference profile using graph edges.

Only the response to NEW item inputs is modified. The reference is fixed.
"""
from common import SEEDS, FOLDS, HERE, data, path, matrices, kernel, write, json, np
from response import _own_gradient, _directions, _exposure
from edits import obs


def user_update(C,delta,du,odd_mass):
    """du is the ordinary W @ delta. C may also be a sparse matrix."""
    return du-odd_mass*(C@delta)


def run(fold):
    tr,te=data(fold)
    k,t=json.loads((HERE/f'extension-{fold}.json').read_text(encoding='utf8'))['light']
    C=kernel(tr)
    n,m=tr.shape
    F=matrices(C)[k]
    seen=tr>0
    ids=np.flatnonzero((te>=4).any(1))
    edges=tr>=4
    a,b=[np.sqrt(edges.sum(axis)/edges.sum()) for axis in (1,0)]
    W,M=F[:n,n:],F[n:,n:]
    mass=((k+1)//2)/(k+1)
    L=W-mass*C
    # A simpler nonnegative control satisfying the same unilateral guarantee.
    masked=W*(~seen)
    assert np.array_equal(L[~seen],W[~seen])
    assert np.allclose(L@b,0) and np.allclose(a@L,0)
    if k==3:
        assert np.allclose(L,((C@C.T)@C-C)/4)
    movable=np.flatnonzero(edges.sum(0)>=5)
    by_degree=np.argsort(edges.sum(0)[movable],kind='stable')
    rows=[]
    for seed in SEEDS:
        X=np.load(path(fold,'extended',k,seed,t),allow_pickle=False).astype(float)
        Y=F@X
        P,V=Y[:n],Y[n:]
        initial=X[n+movable]
        subset=np.random.default_rng(seed+312).choice(movable,round(len(movable)*.1),replace=False)
        _,p,base=_exposure(P,V,seen)
        grad=_own_gradient(P,V,W,M,p)
        active,rand,z=_directions(initial,grad[movable],seed)
        common,_,zc=_directions(initial,np.broadcast_to(P.mean(0),initial.shape),seed)
        assert z==zc==0
        err={}
        for name,w in [('local',L),('masked',masked),('freeze',np.zeros_like(W)),
                       ('degree',W-mass*np.outer(a,b))]:
            diff=_own_gradient(P,V,w,M,p)-grad
            err[name]=float(np.linalg.norm(diff[movable])/np.linalg.norm(grad[movable]))
        assert err['local']==0 and err['masked']==0
        # Finite unilateral changes. Recompute all candidate logits including the other items.
        checks=[]
        for pos in by_degree[[0,len(movable)//2,-1]]:
            i=movable[pos]
            for h,degrees in ((active[pos],10),(rand[pos],60)):
                th=np.deg2rad(degrees)
                d=(np.cos(th)-1)*initial[pos]+np.sin(th)*h
                V1=V+M[:,i,None]*d
                def own(dp):
                    return _exposure(P+dp,V1,seen)[2][i]
                f=own(W[:,i,None]*d)
                l=own(L[:,i,None]*d)
                assert abs(f-l)<1.e-14
                checks.append(dict(item=int(i+1),degrees=degrees,full=float(f),
                                   local=float(l),freeze=float(own(0))))
        def scenario(direction,angle,partial=False):
            th=np.deg2rad(angle)
            d=np.zeros_like(V)
            d[movable]=(np.cos(th)-1)*initial+np.sin(th)*direction
            group=subset if partial else movable
            if partial:
                d[~np.isin(np.arange(m),subset)]=0
            _,_,q=_exposure(P,V+M.diagonal()[:,None]*d,seen)
            changed=V+M@d
            du=W@d
            corrected=user_update(C,d,du,mass)
            assert np.allclose(corrected,L@d)
            ratio=np.linalg.norm(corrected)/np.linalg.norm(d)
            if k==3:
                assert ratio<=1/(6*np.sqrt(3))+1.e-14
            def score(change):
                log,_,f=_exposure(P+change,changed,seen)
                return dict(obs(log,f,q,te,ids),
                            win_fraction=float(np.mean(f[group]>base[group])),
                            active_share_delta=float((f[group]-base[group]).sum()))
            return dict(full=score(du),local=score(corrected),masked=score(masked@d),
                        freeze=score(0),gain=float(ratio),
                        retained=float(np.sum(corrected**2)/np.sum(du**2)))
        result=dict(all10=scenario(active,10),all5=scenario(active,5),
                    subset10=scenario(active,10,True),random10=scenario(rand,10),
                    common10=scenario(common,10))
        rows.append(dict(fold=fold,seed=seed,k=k,steps=t,gradient_error=err,
                         unilateral=checks,results=result))
        print(fold,seed,[(s,round(result['all10'][s]['hard_hhi'],6))
                         for s in ('full','local','masked','freeze')],flush=True)
    write(HERE/f'local-{fold}.json',rows)


if __name__=='__main__':
    for fold in FOLDS:
        run(fold)
