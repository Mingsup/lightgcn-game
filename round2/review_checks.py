"""Recheck identifiability and attenuation from frozen round2 checkpoints.

Run with Python and NumPy. Writes only review_checks.json. No refitting.
"""
from common import data, matrices, kernel, FOLDS, SEEDS, HERE, path, np, json, write
from response import _directions, _exposure, _own_gradient, TAU
from edits import obs


def rank_certificate(edges, unseen):
    """One row and three columns over F_65537. Nonzero implies rank over Q."""
    prime=65537
    R=edges.astype(np.int64)
    def inverse(d):
        return np.array([pow(int(x),-1,prime) if x else 0 for x in d],dtype=np.int64)
    dinv, einv=inverse(R.sum(1)),inverse(R.sum(0))
    for u in np.flatnonzero(dinv):
        cols=np.flatnonzero(unseen[u] & (R.sum(0)>=5))[:3]
        if len(cols)<3:
            continue
        # B_k=C(C^T C)^k. Strip fixed row and column factors sqrt(1/d).
        row=R[u]
        witness=[]
        for _ in range(3):
            t=((row*einv%prime)@R.T)%prime
            row=((t*dinv%prime)@R)%prime
            witness.append(row[cols].tolist())
        (a,b,c),(d,e,f),(g,h,i)=witness
        det=(a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g))%prime
        if det:
            return dict(user=int(u+1),movies=(cols+1).tolist(),entries=witness,mod=prime,det=det)
    raise ValueError("No certificate at selected entries")


def cycles(edges):
    n,m=edges.shape
    parent=list(range(n+m))
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    dim=0
    for u,i in zip(*np.nonzero(edges)):
        a,b=root(u),root(n+i)
        if a==b:
            dim+=1
        else:
            parent[a]=b
    return int(dim)


def gram(bases):
    X=np.stack([s.ravel() for s in bases])
    X/=np.linalg.norm(X,axis=1,keepdims=True)
    return np.linalg.eigvalsh(X@X.T).tolist()


def cycle_example(P,V,C,L,M,a,b,seen,movable,active,start):
    """u1 seed 17. Check a single 4-cycle, not a fitted or selected model."""
    i,j=0,24
    sel=np.ix_([0,1],[i,j])
    assert np.all(C[sel]>0) and i in movable and j in movable
    H=np.zeros_like(L)
    H[sel]=.25*C[sel]*np.array([[1,-1],[-1,1]])
    assert np.all(H[~seen]==0) and np.allclose(H@b,0) and np.allclose(a@H,0)
    pos=np.searchsorted(movable,i)
    theta=np.deg2rad(10)
    d=(np.cos(theta)-1)*start[pos]+np.sin(theta)*active[pos]
    V1=V+M[:,i,None]*d
    def compare(A):
        P1=P+A[:,i,None]*d
        _,p,shares=_exposure(P1,V1,seen)
        gradient=_own_gradient(P1,V1,A,M,p)
        return shares,np.sum(active*gradient[movable],axis=1)
    old,g=compare(L)
    new,h=compare(L+H)
    assert np.array_equal(old[[i,j]],new[[i,j]])
    k=int(np.argmax(abs(h-g)))
    assert movable[k] not in (i,j) and abs(h[k]-g[k])>1.e-10
    return dict(users=[1,2],movies=[1,25],mover=1,own=float(old[i]),own_after=float(new[i]),
                max_derivative_movie=int(movable[k]+1),before=float(g[k]),after=float(h[k]))


def run(fold):
    tr,te=data(fold)
    n=len(tr)
    seen=tr>0
    edge=tr>=4
    movable=np.flatnonzero(edge.sum(0)>=5)
    eligible=np.flatnonzero((te>=4).any(1))
    C=kernel(tr)
    G=C@C.T
    c3=G@C
    c5=G@c3
    c7=G@c5
    B=[c3,c5,c7]
    F=matrices(C)[3]
    W,M=F[:n,n:],F[n:,n:]
    L=W-.5*C
    a,b=(np.sqrt(edge.sum(axis)/edge.sum()) for axis in (1,0))
    assert np.allclose(L@b,0) and np.allclose(a@L,0)
    assert np.array_equal(L[~seen],W[~seen])
    sigma=np.sqrt(np.maximum(0,np.linalg.eigvalsh(G)))
    norm=float(np.max(sigma*(1-sigma**2))/4)
    info=dict(fold=fold,gram=gram([x[~seen] for x in B]),
              certificate=rank_certificate(edge,~seen),operator_norm=norm,
              positive_edges=int(edge.sum()),neg=int((L[edge]<0).sum()),
              pos=int((L[edge]>0).sum()),cycles=cycles(edge),
              active_cycles=cycles(edge[:,movable]),runs=[])
    archived=json.loads((HERE/f'local-{fold}.json').read_text(encoding='utf8'))
    for seed in SEEDS:
        prev=next(r for r in archived if r['seed']==seed)
        assert prev['k']==3
        X=np.load(path(fold,'extended',3,seed,prev['steps']),allow_pickle=False).astype(float)
        Y=F@X
        P,V=Y[:n],Y[n:]
        _,p,base=_exposure(P,V,seen)
        grad=_own_gradient(P,V,W,M,p)
        start=X[n+movable]
        active,rand,z=_directions(start,grad[movable],seed)
        assert not z
        # Per-item Jacobian diagonal in the FIXED original angular directions.
        mu=p@V
        impact=p[:,movable]*(np.sum(V[movable]*active,axis=1)-mu@active.T)/(n*TAU)
        derivative=np.stack([np.sum(x[:,movable]*impact,axis=0) for x in B])
        assert np.all(C[:,movable]*impact==0)
        diag=gram(derivative)
        assert diag[0]>1.e-10
        check=_own_gradient(P,V,W+c5,M,p)-grad
        assert np.allclose((check[movable]*active).sum(1),derivative[1],rtol=1.e-7,atol=1.e-16)
        result=dict(seed=seed,directional_gram=diag)
        if (fold,seed)==(1,17):
            result['cycle']=cycle_example(P,V,C,L,M,a,b,seen,movable,active,start)
        for scenario,direction in [('all10',active),('random10',rand)]:
            th=np.deg2rad(10)
            delta=np.zeros_like(V)
            delta[movable]=(np.cos(th)-1)*start+np.sin(th)*direction
            changed=V+M@delta
            du=W@delta
            dl=L@delta
            scale=float(np.linalg.norm(dl)/np.linalg.norm(du))
            measured=dict(scale=scale,energy=scale**2)
            assert np.isclose(measured['energy'],prev['results'][scenario]['retained'])
            for name,change in [('full',du),('local',dl),('freeze',0.),('scaled',scale*du)]:
                log,_,freq=_exposure(P+change,changed,seen)
                metrics=obs(log,freq,base,te,eligible)
                measured[name]=dict(ndcg=metrics['ndcg10'],top10_hhi=metrics['hard_hhi'],
                                    win=float(np.mean(freq[movable]>base[movable])))
                if name!='scaled':
                    expected=prev['results'][scenario][name]
                    assert abs(metrics['ndcg10']-expected['ndcg10'])<1.e-12
                    assert abs(metrics['hard_hhi']-expected['hard_hhi'])<1.e-12
                    assert abs(measured[name]['win']-expected['win_fraction'])<1.e-12
            result[scenario]=measured
        info['runs'].append(result)
    print('fold',fold,info['gram'],info['certificate']['det'],info['cycles'],
          info['active_cycles'],[r['directional_gram'][0] for r in info['runs']],flush=True)
    return info


if __name__=='__main__':
    all_folds=[run(f) for f in FOLDS]
    write(HERE/'review_checks.json',all_folds)
    for scenario in ('all10','random10'):
        cases=[run[scenario] for f in all_folds for run in f['runs']]
        print(scenario,'energy',np.mean([r['energy'] for r in cases]))
        for name in ('full','local','freeze','scaled'):
            print(name,np.mean([[r[name][k] for k in ('ndcg','top10_hhi','win')] for r in cases],axis=0))
