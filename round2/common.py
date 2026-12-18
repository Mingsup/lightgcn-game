"""Paired internal split and ranking metrics shared by the experiments."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
CACHE=HERE.parent/'local-data'/'r2'
CACHE.mkdir(exist_ok=True,parents=True)
DATA=HERE.parent/'local-data'/'ml-100k.zip'
SEEDS=(17,29,43)
STEPS=(35,70,105,140)
FOLDS=(1,2,3,4,5)
BETAS=(0.,.03,.1,.3,1.,3.)


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def data(fold):
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()=='50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229'
    with zipfile.ZipFile(DATA) as z:
        def read(part):
            tr=np.zeros((943,1682),dtype='i1')
            with z.open(f'ml-100k/u{fold}.'+part) as src:
                u,i,v=np.loadtxt(src,dtype=int,usecols=(0,1,2)).T
            tr[u-1,i-1]=v
            return tr
        tr,te=read('base'),read('test')
    assert np.count_nonzero(tr)==80000 and np.count_nonzero(te)==20000
    assert not np.any((tr>0)&(te>0))
    return tr,te


def inner_split(full,fold):
    rng=np.random.default_rng(20261218+fold)
    val=np.zeros_like(full)
    for u,row in enumerate(full):
        cand=np.flatnonzero(row)
        take=rng.choice(cand,size=len(cand)//10,replace=False)
        val[u,take]=row[take]
    part=full-val
    assert not np.any((part>0)&(val>0)) and np.array_equal(part+val,full)
    return part,val


def kernel(tr):
    A=(tr>=4).astype(float)
    return A/np.sqrt(np.outer(A.sum(1).clip(1),A.sum(0).clip(1)))


def matrices(C):
    u,i=C.shape
    I,J=np.eye(u),np.eye(i)
    U,V=C@C.T,C.T@C
    return [np.eye(u+i),np.block([[I,C],[C.T,J]])/2,
            np.block([[I+U,C],[C.T,J+V]])/3,
            np.block([[I+U,C+U@C],[(C+U@C).T,J+V]])/4]


class Rank:
    def __init__(self,tr,te):
        rel=te>=4
        self.ids=np.flatnonzero(rel.any(1))
        self.seen=tr[self.ids]>0
        self.truth=rel[self.ids]
        self.count=self.truth.sum(1)
        self.weights=1/np.log2(np.arange(2,12))
        self.idcg=np.cumsum(self.weights)[np.minimum(self.count,10)-1]
        self.items=tr.shape[1]

    def rows(self,score):
        s=score[self.ids].copy()
        assert np.isfinite(s).all()
        s[self.seen]=-np.inf
        # Stable sort fixes tie-breaking by increasing original movie ID.
        order=np.argsort(-s,axis=1,kind='stable')[:,:10]
        hits=np.take_along_axis(self.truth,order,axis=1)
        return np.column_stack(((hits@self.weights)/self.idcg,
                                 hits.sum(1)/self.count)), order

    def evaluate(self,score):
        arr,order=self.rows(score)
        counts=np.bincount(order.ravel(),minlength=self.items)
        return dict(ndcg10=float(arr[:,0].mean()),recall10=float(arr[:,1].mean()),
                    coverage=float(np.mean(counts>0)),top10_hhi=float(np.sum((counts/order.size)**2)))


def forward(F,x,n):
    y=F@x.astype(float)
    return y[:n]@y[n:].T


def path(fold,part,k,seed,step):
    return CACHE/f'u{fold}_{part}_k{k}_s{seed}_t{step}.npy'
