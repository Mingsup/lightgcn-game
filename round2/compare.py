"""Compare a game on predicted shared audience to history and popularity controls."""
from common import (HERE, CACHE, SEEDS, FOLDS, BETAS, Rank, data, inner_split,
                    kernel, matrices, forward, path, write, np, json)
import sys

RIDGE=(25.,100.,400.,1600.)
KINDS=('audience','popularity','residual','history')


def filters(C,P,V,seen):
    # W = row probabilities under the frozen fitted model. No test feedback.
    logits=P@V.T
    logits[seen]=-np.inf
    W=np.exp(logits-logits.max(axis=1,keepdims=True))
    W/=W.sum(axis=1,keepdims=True)
    d=W.sum(axis=0)
    A=W/np.sqrt(np.maximum(d,1e-100))
    v=np.sqrt(d/d.sum())
    assert np.max(np.abs(A.T@(A@v)-v))<1.e-10
    # Share the expensive spectral decomposition across the full beta grid.
    # If H=A.T@A, (I+beta*H)^-1 V = V - beta*A.T@(I+beta*A@A.T)^-1@(A@V).
    def solve(A):
        values,Q=np.linalg.eigh(A@A.T)
        assert values.min()>-1e-9 and values.max()<1+1e-9
        right=Q.T@(A@V)
        return lambda beta:beta*(A.T@(Q@(right/(1+beta*values[:,None]))))
    pred,hist=solve(A),solve(C)
    def adjust(kind,beta):
        if beta==0:
            return V
        common=(beta/(1+beta))*v[:,None]*(v@V)
        if kind=='history':
            Z=V-hist(beta)
            check=Z+beta*(C.T@(C@Z))
        elif kind=='audience':
            Z=V-pred(beta)
            check=Z+beta*(A.T@(A@Z))
        elif kind=='residual':
            Z=V-pred(beta)+common
            check=Z+beta*(A.T@(A@Z)-v[:,None]*(v@Z))
        elif kind=='popularity':
            Z=V-common
            check=Z+beta*v[:,None]*(v@Z)
        else:
            raise KeyError(kind)
        assert np.max(np.abs(V-check))<2.e-8
        return Z
    return adjust


def ease(tr,ridge):
    X=(tr>=4).astype(float)
    # Woodbury implementation with zero diagonal, fit only on binary positives.
    Q=X@X.T
    Q.flat[::len(Q)+1]+=ridge
    B=X.T@np.linalg.solve(Q,X)
    diag=1-B.diagonal().copy()
    assert min(diag)>0
    B/=diag[None,:]
    np.fill_diagonal(B,0)
    return X@B


def compute(fold,gpu=None):
    full,test=data(fold)
    ext=gpu is not None
    record_type='extension' if ext else 'fit'
    log=json.loads((HERE/f'{record_type}-{fold}.json').read_text(encoding='utf-8'))
    light=tuple(log['light'])
    mf=tuple(log['mf'])
    report=dict(fold=fold,light=light,mf=mf,chosen={},validation={},test=[])
    chosen=report['chosen']
    raw={}
    for part,(tr,other) in [('inner',inner_split(full,fold)),('outer',(full,test))]:
        C=kernel(tr)
        F=matrices(C)
        rank=Rank(tr,other)
        if part=='inner':
            scores={reg:rank.evaluate(ease(tr,reg))['ndcg10'] for reg in RIDGE}
            chosen['ease']=max(scores,key=scores.get)
            report['validation']['ease']=scores
            val={key:{b:[] for b in BETAS} for key in KINDS}
        else:
            report['n_eval']=len(rank.ids)
            raw['users']=rank.ids
            es=ease(tr,chosen['ease'])
        for seed in SEEDS:
            def load(key):
                if ext and part=='inner':
                    import cuda_train as cu
                    k,t=key
                    b=cu.sample(tr,seed,t)
                    return cu.fit(gpu,F[k],b,(t,))[0][t].astype(float)
                if ext and part=='outer' and key!=(3,70):
                    return np.load(path(fold,'extended',key[0],seed,key[1]),allow_pickle=False).astype(float)
                return np.load(path(fold,part,key[0],seed,key[1]),allow_pickle=False).astype(float)
            n=len(tr)
            Y=F[light[0]]@load(light)
            P,V=Y[:n],Y[n:]
            adjust=filters(C,P,V,tr>0)
            if part=='inner':
                base=rank.evaluate(P@V.T)['ndcg10']
                for kind in KINDS:
                    for b in BETAS:
                        ndcg=rank.evaluate(P@adjust(kind,b).T)['ndcg10'] if b else base
                        val[kind][b].append(ndcg)
            else:
                metrics={}
                def record(name,score):
                    metrics[name]=rank.evaluate(score)
                    raw[f'{seed}_{name}']=rank.rows(score)[0]
                record('ease',es)
                record('mf',forward(F[0],load(mf),n))
                record('prior3',forward(F[3],load((3,70)),n))
                record('light',P@V.T)
                for kind in KINDS:
                    record(kind,P@adjust(kind,chosen[kind]).T)
                report['test'].append(dict(seed=seed,metrics=metrics))
        if part=='inner':
            for kind in KINDS:
                means={b:float(np.mean(v)) for b,v in val[kind].items()}
                report['validation'][kind]=means
                chosen[kind]=max(means,key=means.get)
            print('Validation choices:',fold,chosen,flush=True)
    suffix='long-' if ext else ''
    np.savez_compressed(CACHE/f'paired-{suffix}{fold}.npz',**raw)
    write(HERE/f'comparison-{suffix}{fold}.json',report)
    print(fold,{k:round(float(np.mean([r['metrics'][k]['ndcg10'] for r in report['test']])),6)
                for k in report['test'][0]['metrics']},flush=True)


if __name__=='__main__':
    gpu=None
    if '--long' in sys.argv:
        import cuda_train as cu
        gpu=cu.Device()
    try:
        for fold in FOLDS:
            compute(fold,gpu)
    finally:
        if gpu is not None:
            gpu.close()
