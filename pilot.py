"""MovieLens 100K sanity check. This tests a frozen scoring rule, not a creator behavior model."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import hashlib
import zipfile
import numpy as np
from gate import gate

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'local-data' / 'ml-100k.zip'
SHA = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def data():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Use the unmodified GroupLens MovieLens 100K zip")
    with zipfile.ZipFile(ARCHIVE) as z:
        def read(part):
            with z.open('ml-100k/u1.'+part) as inp:
                u,i,r = np.loadtxt(inp,dtype=int,usecols=(0,1,2)).T
            out = np.zeros((943,1682),dtype=np.int8)
            out[u-1,i-1] = r
            return out
        train,test = read('base'),read('test')
    assert np.count_nonzero(train)==80000 and np.count_nonzero(test)==20000
    assert not np.any((train>0)&(test>0))
    return train, test


def blocks(train):
    adj = (train>=4).astype(float)
    C = adj / np.sqrt(np.maximum(adj.sum(1),1)[:,None]*np.maximum(adj.sum(0),1))
    uu, ii = C@C.T, C.T@C
    W = (C+uu@C)/4
    M = (np.eye(ii.shape[0])+ii)/4
    T = (np.eye(uu.shape[0])+uu)/4
    return T,W,M


def train_bpr(train, F, seed, epochs=70, dim=32):
    # Full-batch Adam, one resampled unobserved negative per positive per step.
    rng = np.random.default_rng(seed)
    n,m = train.shape
    x = rng.normal(0,.1,size=(n+m,dim)).astype('f')
    a,b = np.zeros_like(x),np.zeros_like(x)
    u,i=np.nonzero(train>=4)
    for t in range(1,epochs+1):
        j = rng.integers(m,size=u.size)
        while (bad:=train[u,j]>0).any():
            j[bad] = rng.integers(m,size=bad.sum())
        emb = F@x
        q,v = emb[:n],emb[n:]
        diff = v[i]-v[j]
        logit = np.einsum('ij,ij->i',q[u],diff)
        coeff = -1/(1+np.exp(np.clip(logit,-40,40)))
        # Gradient in score space, accumulating repeated u,j indices.
        grad = np.zeros((n,m),dtype='f')
        grad[u,i] = coeff
        np.add.at(grad,(u,j),-coeff)
        dx = (F @ np.vstack([grad@v,grad.T@q]))/u.size + 1e-6*x
        a = .9*a+.1*dx
        b = .999*b+.001*dx*dx
        x -= .03*(a/(1-.9**t))/(np.sqrt(b/(1-.999**t))+1e-8)
    return x.astype(float)


def envelope(p, q, h, v, diag, lower, r, eps=.05):
    # Conservative O(n) scalar reductions, given v = M_C r and
    # h_i = <H_i,q/||q||>. lower is precomputed over all items.
    norm = np.linalg.norm(q)
    if norm<1e-12:
        return 0.
    rest = np.maximum(0,v-diag*r-h+np.max(v+h))
    worst = np.max(p@r-p*r + p*rest/lower)
    return 1. if worst <= (1-eps)*norm else float((1-eps)*norm/worst)


def eval_seed(train, test, T, W, M, initial, limit, seed, audit=None):
    U, X = initial[:len(train)], initial[len(train):]
    P, V = T@U+W@X, W.T@U+M@X
    radius = np.linalg.norm(X,axis=1)
    fixed, mass = W.T@U, M@radius
    base = P@V.T
    base[train>0] = -np.inf
    lower = M.diagonal()-np.partition(M,-2,axis=0)[-2]
    assert np.min(lower)>0
    users = np.where((test>=4).any(1))[0]
    examples=[]
    for u in users:
        seen = train[u]>0
        cand = np.argsort(-base[u],kind='stable')[:min(limit,int((~seen).sum()))]
        p,r = W[u,cand],radius[cand]
        # The slate and radii are locked before any hypothetical change of direction.
        content = p@X[cand]
        q = P[u]-content
        if limit<1000:
            m = M[np.ix_(cand,cand)]
            H = V[cand]-m@X[cand]
            gain = gate(q,H,p,m,r)
            if limit==50:
                safe = envelope(p,q,H@(q/np.linalg.norm(q)),m@r,
                                m.diagonal(),lower[cand],r)
                assert safe<=gain+1e-10 and gain<=gate(q,H,p,m,r,exact=True)+1e-10
        else:
            # Reuse the static background instead of forming a dense slate submatrix.
            old = np.flatnonzero(seen)
            H = fixed[cand] + M[np.ix_(cand,old)]@X[old]
            v = mass[cand] - M[np.ix_(cand,old)]@radius[old]
            gain = envelope(p,q,H@(q/np.linalg.norm(q)),v,M.diagonal()[cand],lower[cand],r)
            if audit is not None and gain < 1:
                m = M[np.ix_(cand,cand)]
                tighter = gate(q,H,p,m,r)
                refined = gate(q,H,p,m,r,refine=True) if tighter<1 else 1.0
                assert gain <= tighter + 1e-9 and tighter <= refined + 1e-9
                audit.append((tighter,refined))
        assert np.allclose(q+content,P[u])
        examples.append((u,cand,gain,V[cand]@q,V[cand]@content))
    gains = np.array([row[2] for row in examples])
    print('seed',seed,'slate',limit,'n',len(users),'gate active',int((gains<1).sum()),
          'min/mean',gains.min(),gains.mean(),flush=True)
    metrics = {}
    for name,lam in [('base',1.),('gate',None),('fixed',gains.mean()),('off',0.)]:
        each=[]
        for u,cand,gain,A,B in examples:
            order = np.argsort(-(A+(gain if lam is None else lam)*B),kind='stable')[:10]
            rel = test[u,cand[order]]>=4
            count = (test[u]>=4).sum()
            discount = 1/np.log2(np.arange(2,12))
            each.append([rel.sum()/count, (rel@discount)/discount[:count].sum(),
                         int(not np.array_equal(order,np.arange(10)))])
        metrics[name] = np.array(each)
        print(' ',name,np.mean(each,axis=0),flush=True)
    return gains,metrics


def main():
    train, test = data()
    T,W,M = blocks(train)
    F = np.block([[T,W],[W.T,M]]).astype('f')
    print('Training positives:',int((train>=4).sum()),flush=True)
    runs = {}
    for seed in (17,29,43):
        initial = train_bpr(train,F,seed)
        for limit in (50,200,1682):
            runs.setdefault(limit,[]).append(eval_seed(train,test,T,W,M,initial,limit,seed))
    lines = ['# MovieLens 100K pilot','',
             'GroupLens u1 split. Fixed scoring lists. Three paired seeds (17, 29, 43).',
             'All columns are descriptive statistics. Changed means ordered top 10 differs.',
             'The larger-list envelope uses a looser bound than the 50/200-list rule.','',
             '| Candidates | Scoring | Active fraction | Mean gain | Recall@10 | NDCG@10 | Changed |',
             '|---|---|---:|---:|---:|---:|---:|']
    for limit, samples in runs.items():
        gains = np.concatenate([s[0] for s in samples])
        for name in ('base','gate','fixed','off'):
            values = np.stack([m[name] for _,m in samples]).mean((0,1))
            frac = f'{(gains<1).mean():.6f}' if name=='gate' else '—'
            mean = dict(base=1,off=0,gate=gains.mean(),fixed=gains.mean())[name]
            label = 'all unseen' if limit==1682 else str(limit)
            lines.append(f'| {label} | {name} | {frac} | {mean:.6f} | '+
                         ' | '.join(f'{v:.6f}' for v in values)+' |')
    lines += ['','## Individual seeds','',
              '| Candidates | Seed | Requests | Active | Min gain | Mean gain | Base NDCG | Gate NDCG |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for limit, samples in runs.items():
        for seed,(g,m) in zip((17,29,43),samples):
            label = 'all unseen' if limit==1682 else str(limit)
            lines.append(f'| {label} | {seed} | {len(g)} | {int((g<1).sum())} | {g.min():.6f} | '
                         f'{g.mean():.6f} | {m["base"][:,1].mean():.6f} | {m["gate"][:,1].mean():.6f} |')
    (HERE/'pilot-results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
