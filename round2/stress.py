"""Exploratory controls for filtering only the user side of an input edit."""
from common import SEEDS, FOLDS, HERE, data, path, matrices, kernel, write, json, np
from response import _own_gradient, _directions, _exposure
from edits import obs


def run(fold):
    tr,te=data(fold)
    k,t=json.loads((HERE/f'extension-{fold}.json').read_text(encoding='utf8'))['light']
    n,m=tr.shape
    F=matrices(kernel(tr))[k]
    seen=tr>0
    ids=np.flatnonzero((te>=4).any(1))
    edges=tr>=4
    a,b=[np.sqrt(edges.sum(axis)/edges.sum()) for axis in (1,0)]
    W,M=F[:n,n:],F[n:,n:]
    mass=((k+1)//2)/(k+1)
    Wp=W-mass*np.outer(a,b)
    assert np.allclose(Wp@b,0) and np.allclose(a@Wp,0)
    movable=np.flatnonzero(edges.sum(0)>=5)
    negative=float((Wp[:,movable][(~seen[:,movable])&(a[:,None]>0)]<0).mean())
    rows=[]
    for seed in SEEDS:
        X=np.load(path(fold,'extended',k,seed,t),allow_pickle=False).astype(float)
        Y=F@X
        P,V=Y[:n],Y[n:]
        initial=X[n+movable]
        subset=np.random.default_rng(seed+312).choice(movable,round(len(movable)*.1),replace=False)
        _,p,_=_exposure(P,V,seen)
        active,rand,z=_directions(initial,_own_gradient(P,V,W,M,p)[movable],seed)
        adaptive,_,za=_directions(initial,_own_gradient(P,V,Wp,M,p)[movable],seed)
        common,_,zc=_directions(initial,np.broadcast_to(P.mean(0),initial.shape),seed)
        assert z==za==zc==0
        def scenario(direction,angle,partial=False):
            th=np.deg2rad(angle)
            d=np.zeros_like(V)
            d[movable]=(np.cos(th)-1)*initial+np.sin(th)*direction
            if partial:
                d[~np.isin(np.arange(m),subset)]=0
            assert np.allclose(np.linalg.norm(X[n:]+d,axis=1),np.linalg.norm(X[n:],axis=1))
            _,_,q=_exposure(P,V+M.diagonal()[:,None]*d,seen)
            changed=V+M@d
            du=W@d
            adjusted=du-mass*a[:,None]*(b@d)
            assert np.allclose(adjusted,Wp@d)
            assert np.isclose(np.sum(du**2)-np.sum(adjusted**2),mass**2*np.sum((b@d)**2))
            scale=np.linalg.norm(adjusted)/np.linalg.norm(du)
            # Subtract the unweighted mean input before user propagation.
            centered=W@(d-d.mean(axis=0))
            # Same correction magnitude convention, replacing both singular vectors.
            uniform=du-mass*d.sum(0)/np.sqrt(n*m)
            def score(change):
                log,_,f=_exposure(P+change,changed,seen)
                return obs(log,f,q,te,ids)
            return dict(input_share=float(np.sum((b@d)**2)/np.sum(d**2)),
                        removed_user_share=float(1-scale**2),
                        full=score(du),degree=score(adjusted),freeze=score(0),
                        centered=score(centered),uniform=score(uniform),scaled=score(scale*du))
        result=dict(all10=scenario(active,10),all5=scenario(active,5),
                    subset10=scenario(active,10,True),random10=scenario(rand,10),
                    common10=scenario(common,10),adaptive10=scenario(adaptive,10))
        rows.append(dict(fold=fold,seed=seed,k=k,steps=t,movable=len(movable),
                         negative_unseen=negative,results=result))
        print(fold,seed,[(s,round(result['all10'][s]['hard_hhi'],6))
                         for s in ('full','degree','freeze','centered','scaled')],flush=True)
    write(HERE/f'stress-{fold}.json',rows)


if __name__=='__main__':
    for fold in FOLDS:
        run(fold)
