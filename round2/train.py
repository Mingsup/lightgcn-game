"""Fit on inner training, select with validation, then refit without test labels."""
from common import (np, CACHE, HERE, SEEDS, STEPS, FOLDS, kernel, matrices,
                    data, inner_split, path, write, Rank, forward)
import cuda_train as cu
import time


def train(gpu,fold):
    full,_=data(fold)
    tr,va=inner_split(full,fold)
    rank=Rank(tr,va)
    F=matrices(kernel(tr))
    grid={}
    seconds=0.
    for seed in SEEDS:
        batch=cu.sample(tr,seed,max(STEPS))
        for k in range(4):
            out,dt=cu.fit(gpu,F[k],batch,STEPS,check=(fold==1 and seed==17 and k==3))
            seconds+=dt
            for t,x in out.items():
                m=rank.evaluate(forward(F[k],x,len(tr)))
                grid.setdefault((k,t),[]).append(m['ndcg10'])
                np.save(path(fold,'inner',k,seed,t),x,allow_pickle=False)
    def best(keys):
        return max(keys,key=lambda key:np.mean(grid[key]))
    mf=best([(0,t) for t in STEPS])
    light=best([(k,t) for k in (1,2,3) for t in STEPS])
    print('selected',fold,light,mf,flush=True)
    log=dict(fold=fold,gpu=gpu.name,n_valid=len(rank.ids),light=light,mf=mf,
             grid=[dict(k=k,steps=t,val_ndcg=v) for (k,t),v in grid.items()])
    del F
    F=matrices(kernel(full))
    for seed in SEEDS:
        batch=cu.sample(full,seed,max(STEPS))
        for k in sorted({0,3,light[0]}):
            ts=sorted({t for h,t in [mf,light,(3,70)] if h==k})
            out,dt=cu.fit(gpu,F[k],batch,ts)
            seconds+=dt
            for t,x in out.items():
                np.save(path(fold,'outer',k,seed,t),x,allow_pickle=False)
    log['fit_loop_seconds']=seconds
    write(HERE/f'fit-{fold}.json',log)
    print('completed',fold,round(seconds,3),flush=True)


if __name__=='__main__':
    start=time.perf_counter()
    gpu=cu.Device()
    print(gpu.name,flush=True)
    try:
        for fold in FOLDS:
            train(gpu,fold)
    finally:
        gpu.close()
    print('elapsed',time.perf_counter()-start,flush=True)
