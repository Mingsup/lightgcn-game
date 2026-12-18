"""Sensitivity check because step 140 won all five initial inner validation grids."""
from common import (np, HERE, SEEDS, FOLDS, STEPS, kernel, matrices,
                    data, inner_split, path, write, json, Rank, forward)
import cuda_train as cu


def extend(gpu,fold):
    full,test=data(fold)
    tr,va=inner_split(full,fold)
    rank=Rank(tr,va)
    ts=STEPS+(210,280,420,560)
    F=matrices(kernel(tr))
    grid={}
    for seed in SEEDS:
        batch=cu.sample(tr,seed,max(ts))
        for k in range(4):
            out,_=cu.fit(gpu,F[k],batch,ts)
            for t,x in out.items():
                if t in STEPS:
                    # New last-bit rounding from atomic sums should not affect the comparison.
                    old=np.load(path(fold,'inner',k,seed,t))
                    assert np.max(np.abs(old-x))<.002
                score=forward(F[k],x,len(tr))
                grid.setdefault((k,t),[]).append(float(np.mean(rank.rows(score)[0][:,0])))
    mf=max((key for key in grid if key[0]==0),key=lambda key:np.mean(grid[key]))
    light=max((key for key in grid if key[0]>0),key=lambda key:np.mean(grid[key]))
    print('Extended selection:',fold,light,mf,flush=True)
    log=dict(fold=fold,light=light,mf=mf,
             grid=[dict(k=k,steps=t,val_ndcg=v) for (k,t),v in grid.items()],test=[])
    del F
    F=matrices(kernel(full))
    outer=Rank(full,test)
    for seed in SEEDS:
        batch=cu.sample(full,seed,max(ts))
        row={'seed':seed}
        for name,(k,t) in [('light',light),('mf',mf)]:
            out,_=cu.fit(gpu,F[k],batch,(t,))
            x=out[t]
            np.save(path(fold,'extended',k,seed,t),x,allow_pickle=False)
            row[name]=outer.evaluate(forward(F[k],x,len(full)))
        log['test'].append(row)
    write(HERE/f'extension-{fold}.json',log)


if __name__=='__main__':
    gpu=cu.Device()
    try:
        for fold in FOLDS:
            extend(gpu,fold)
    finally:
        gpu.close()
