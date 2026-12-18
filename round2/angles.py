"""Sensitivity to two more actions against a fixed all-10-degree profile."""
from common import SEEDS, FOLDS, HERE, data, path, matrices, kernel, write, json, np
from response import _own_gradient, _directions, _exposure
from unilateral import change_one, Device


def run(gpu,fold):
    tr,_=data(fold)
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
        p=_exposure(P,V,seen)[1]
        grad=_own_gradient(P,V,W,M,p)
        active,_,z=_directions(initial,grad[ids],seed)
        assert z==0
        def move(degrees):
            th=np.deg2rad(degrees)
            return (np.cos(th)-1)*initial+np.sin(th)*active
        d=move(10)
        row=dict(fold=fold,seed=seed,movable=len(ids))
        V1=V+M[:,ids]@d
        for name,A in [('full',W),('local',L)]:
            P1=P+A[:,ids]@d
            collective=_exposure(P1,V1,seen)[2][ids]
            row[name]={}
            for angle in (5,15):
                other,check=change_one(gpu,P1,V1,seen,A,M,ids,move(angle)-d,collective)
                row[name][str(angle)]=dict(prefer_switch=int((other>collective).sum()),
                                             prefer_stay=int((other<collective).sum()),
                                             median_gain=float(np.median(other/collective-1)),
                                             check=check)
        rows.append(row)
        print(fold,seed,len(ids),[[row[s][a]['prefer_switch'] for a in ('5','15')]
                                  for s in ('full','local')],flush=True)
    write(HERE/f'angles-{fold}.json',rows)


if __name__=='__main__':
    gpu=Device()
    try:
        gpu.module('unilateral.ptx',['ratio'])
        for fold in FOLDS:
            run(gpu,fold)
    finally:
        gpu.close()
