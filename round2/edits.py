"""Exploratory edit filtering after the initial all-user response experiment.

The frozen reference is the model before the simultaneous changes. A layer
applies only to the difference in the candidate inputs. All changes and the
temperature in this experiment are synthetic.
"""
from common import (SEEDS, HERE, data, path, matrices, kernel, write, json, np)
from response import _own_gradient, _directions, _exposure
import sys


def obs(log,share,ref,te,ids):
    relevant=te[ids]>=4
    # Top 10 with deterministic original-order ties.
    scores=log[ids]
    top=np.argpartition(-scores,9,axis=1)[:,:10]
    top=np.sort(top,axis=1)
    scores10=np.take_along_axis(scores,top,axis=1)
    order=np.take_along_axis(top,np.argsort(-scores10,axis=1,kind='stable'),axis=1)
    boundary=np.min(scores10,axis=1,keepdims=True)
    ties=(scores==boundary).sum(1)>(scores10==boundary).sum(1)
    if ties.any():
        order[ties]=np.argsort(-scores[ties],kind='stable',axis=1)[:,:10]
    hit=np.take_along_axis(relevant,order,axis=1)
    w=1/np.log2(np.arange(2,12))
    g=relevant.sum(1)
    freq=np.bincount(order.ravel(),minlength=te.shape[1])/order.size
    nonzero=ref>0
    kl=ref[nonzero]@np.log(ref[nonzero]/share[nonzero])
    return dict(ndcg10=float(((hit@w)/w.cumsum()[np.minimum(10,g)-1]).mean()),
                recall10=float((hit.sum(1)/g).mean()),hhi=float(share@share),
                hard_hhi=float(freq@freq),kl=float(max(0,kl)),
                tv=float(np.abs(share-ref).sum()/2))


def operators(tr,F,k):
    n,m=tr.shape
    edge=tr>=4
    a,b=np.sqrt(edge.sum(1)/edge.sum()),np.sqrt(edge.sum(0)/edge.sum())
    W,M=F[:n,n:],F[n:,n:]
    mass_u=((k+1)//2)/(k+1)
    mass_i=(k//2)/(k+1)
    D=np.diag(M.diagonal())
    A=M-D
    assert np.allclose(W@b,mass_u*a) and np.allclose((M-np.eye(m)/(k+1))@b,mass_i*b)
    def subtract(left,right):
        w=W-mass_u*np.outer(left,right)
        v=M-mass_i*np.outer(right,right)
        np.fill_diagonal(v,M.diagonal())
        return w,v
    Wp,Mp=subtract(a,b)
    Wu,Mu=subtract(np.full(n,1/np.sqrt(n)),np.full(m,1/np.sqrt(m)))
    # Compare to the same Frobenius-size change to each path, without direction selection.
    def shrink(x,alter):
        t=1-np.linalg.norm(x-alter)/np.linalg.norm(x)
        return t*x
    matched=(shrink(W,Wp),D+shrink(A,Mp-D))
    assert np.allclose(Wp@b,0,atol=1e-12)
    assert np.allclose(np.diag(Mp),np.diag(M))
    return dict(full=(W,M),direct=(np.zeros_like(W),D),user_path=(W,D),
                item_path=(np.zeros_like(W),M),remove_user=(Wp,M),
                remove_item=(W,Mp),project=(Wp,Mp),uniform=(Wu,Mu),matched=matched)


def study(tr,te,k,F,X,seed):
    n=len(tr)
    X=X.astype(float)
    Y=F@X
    P,V=Y[:n],Y[n:]
    seen=tr>0
    ids=np.flatnonzero((te>=4).any(1))
    movable=np.flatnonzero((tr>=4).sum(0)>=5)
    mask=np.random.default_rng(seed+312).choice(movable,round(len(movable)*.1),replace=False)
    ops=operators(tr,F,k)
    log,prob,share=_exposure(P,V,seen)
    out={'initial':obs(log,share,share,te,ids)}
    initial=X[n+movable]
    dirs={}
    for name in ('full','project','direct'):
        grad=_own_gradient(P,V,*ops[name],prob)
        dirs[name],rand,_=_directions(initial,grad[movable],seed)
    dirs['random']=rand
    b=np.sqrt((tr>=4).sum(0)/(tr>=4).sum())
    out['energy_fraction']={}
    def make_change(direction,angle,subset=False):
        theta=np.deg2rad(angle)
        delta=np.zeros_like(V)
        delta[movable]=(np.cos(theta)-1)*initial+np.sin(theta)*direction
        if subset:
            selected=np.zeros(len(V),dtype=bool)
            selected[mask]=True
            delta[~selected]=0
        assert np.allclose(np.linalg.norm(X[n:]+delta,axis=1),np.linalg.norm(X[n:],axis=1))
        return delta
    def one(delta,methods):
        ref_items=V+ops['full'][1].diagonal()[:,None]*delta
        ref_log,_,target=_exposure(P,ref_items,seen)
        rows={}
        for method in methods:
            if method=='direct':
                rows[method]=obs(ref_log,target,target,te,ids)
                continue
            w,m=ops[method]
            log,_,freq=_exposure(P+w@delta,V+m@delta,seen)
            rows[method]=obs(log,freq,target,te,ids)
        if 'project' in methods and 'full' in methods:
            # Same norm in each indirect path, but no directional adjustment.
            # The scale is allowed to exceed 1. It is not fitted on ratings.
            du,dv=ops['full'][0]@delta,(ops['full'][1]-ops['direct'][1])@delta
            pu,pv=ops['project'][0]@delta,(ops['project'][1]-ops['direct'][1])@delta
            gu,gv=[float(np.linalg.norm(a)/np.linalg.norm(b)) for a,b in [(pu,du),(pv,dv)]]
            log,_,freq=_exposure(P+gu*du,ref_items+gv*dv,seen)
            rows['energy']=dict(obs(log,freq,target,te,ids),gu=gu,gv=gv)
        return rows
    for key,angle,subset in [('all10',10,False),('all5',5,False),
                             ('random10',10,False),('subset10',10,True)]:
        delta=make_change(dirs['random' if key=='random10' else 'full'],angle,subset)
        out['energy_fraction'][key]=float(np.sum((b@delta)**2)/np.sum(delta**2))
        methods=list(ops) if key=='all10' else ['full','direct','project','uniform']
        out[key]=one(delta,methods)
    # Recompute each creator's tangent against that layer at the same initial state.
    # Answers a different question than holding the perturbation fixed.
    out['adaptive10']={'full':out['all10']['full']}
    for method in ('project','direct'):
        delta=make_change(dirs[method],10)
        out['adaptive10'][method]=one(delta,[method])[method]
    return out


def run(fold):
    tr,te=data(fold)
    Fs=matrices(kernel(tr))
    log=json.loads((HERE/f'extension-{fold}.json').read_text(encoding='utf-8'))
    choices={'prior':('outer',3,70),'tuned':('extended',*log['light'])}
    rows=[]
    for label,(part,k,t) in choices.items():
        for seed in SEEDS:
            X=np.load(path(fold,part,k,seed,t),allow_pickle=False)
            metrics=study(tr,te,k,Fs[k],X,seed)
            row=dict(label=label,k=k,steps=t,seed=seed,fold=fold,results=metrics)
            rows.append(row)
            print(fold,label,k,t,seed,[(i,round(metrics['all10'][i]['kl'],6))
                                      for i in ('full','project','uniform')],flush=True)
    write(HERE/f'edit-{fold}.json',rows)


if __name__=='__main__':
    for fold in [int(s) for s in sys.argv[1:]] or range(1,6):
        run(fold)
