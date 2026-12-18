"""Exploratory, separately trained depths. Run after the initial K=3 pilot."""
from pilot import HERE, data, blocks, train_bpr, eval_seed, np


def filters(train, last):
    pos = (train>=4).astype(float)
    C = pos/np.sqrt(np.maximum(pos.sum(1),1)[:,None]*np.maximum(pos.sum(0),1))
    A, B = C@C.T, C.T@C
    T, M = np.eye(len(A)), np.eye(len(B))
    a, b = A, B
    for depth in range(3,last+1,2):
        T,M = T+a,M+b
        F = T/(depth+1), T@C/(depth+1), M/(depth+1)
        if depth==3:
            assert all(np.allclose(x,y) for x,y in zip(F,blocks(train)))
        yield depth,F
        a,b = a@A, b@B


def main():
    train,test = data()
    lines=['# Exploratory depth check','',
           'All unseen items. Models retrained separately at each depth on MovieLens 100K u1.',
           'The list and item input norms are frozen. Outcomes are descriptive.','',
           '| K | Seed | Active / N | Mean gain | Base NDCG@10 | Gate NDCG@10 | Fixed NDCG@10 | Base Recall@10 | Gate Recall@10 | Changed top 10 |',
           '|---|---|---|---|---|---|---|---|---|---|']
    checks = ['','## Recheck of requests with gain below one','',
              'The quadratic and exact directional bounds are rechecked on envelope triggers.',
              'A failure of either sufficient condition does not establish absence of a pure equilibrium.','',
              '| K | Envelope active | Quadratic bound active | Exact directional bound active |',
              '|---|---:|---:|---:|']
    for depth,(T,W,M) in filters(train,9):
        F = np.block([[T,W],[W.T,M]]).astype('f')
        pooled, audit = [], []
        for seed in (17,29,43):
            initial = train_bpr(train,F,seed)
            g,metrics = eval_seed(train,test,T,W,M,initial,1682,seed,audit)
            a,b,c = [metrics[k].mean(0) for k in ['base','gate','fixed']]
            row = np.array([g.mean(),a[1],b[1],c[1],a[0],b[0],b[2]])
            count = int((g<1).sum())
            pooled.append((count,len(g),row))
            lines.append(f'| {depth} | {seed} | {count} / {len(g)} | '+
                         ' | '.join(f'{v:.6f}' for v in row)+' |')
        counts, lengths, values = zip(*pooled)
        lines.append(f'| {depth} | pooled | {sum(counts)} / {sum(lengths)} | '+
                     ' | '.join(f'{v:.6f}' for v in np.mean(values,0))+' |')
        checks.append(f'| {depth} | {len(audit)} | {sum(a<1 for a,b in audit)} | {sum(b<1 for a,b in audit)} |')
    (HERE/'depth-results.md').write_text('\n'.join(lines+checks)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
