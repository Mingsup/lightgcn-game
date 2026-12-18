"""Repeat the response experiment for the original fixed K=3 and 70 steps."""
from common import HERE, SEEDS, FOLDS, data, kernel, matrices, path, write, np
from response import run

if __name__=='__main__':
    rows=[]
    for fold in FOLDS:
        tr,te=data(fold)
        F=matrices(kernel(tr))[3]
        for seed in SEEDS:
            X=np.load(path(fold,'outer',3,seed,70),allow_pickle=False)
            result=run(tr,te,F,X,seed)
            result['fold']=fold
            rows.append(result)
            print(fold,seed,'strategic10',result['scenarios']['strategic_10']['full'],flush=True)
    write(HERE/'behavior.json',rows)
