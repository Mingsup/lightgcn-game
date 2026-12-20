"""Stage C: does being dragged to another semantic code cost an UNEDITED item
item-level recall in a two-level semantic-ID generative retriever?
Pre-registered design: 阶段C计划.md.  Usage: python stage_c.py RULE SEED
Writes results/stage_c/{RULE}_s{SEED}.npz with per-eval-instance outcomes."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import pilot_ml100k as P
import stage_b as B

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "local-data" / "kuairec" / "extracted" / "KuaiRec 2.0" / "data"
OUT = ROOT / "results" / "stage_c"; OUT.mkdir(parents=True, exist_ok=True)
K, M, HIST, E, DELTA = 256, 4096, 50, 40, 0.3
D_PRE, D_EDIT0, D_EDIT1, D_FT0, D_FT1, D_EV0, D_EV1 = 36, 37, 53, 53, 57, 58, 62
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- codes ----------
def replay(rule, seed):
    rng = np.random.default_rng(seed)
    act = B.W_BASE[B.WARM - 1] > P.EPS
    C0 = P.kmeans_init(B.X0[act], B.W_BASE[B.WARM - 1][act], K, rng)
    Dm = P.sqd(B.X0[act], C0); Dm.sort(1)
    lam = 0.1 * np.median(Dm[:, 1] - Dm[:, 0]) / np.median(B.W_BASE[B.WARM - 1][act])
    if rule == "R0": lam = 0.0
    r = "R2" if rule == "R2" else "R1"
    erng = np.random.default_rng([seed, E, 37])
    sched, used = {}, set()
    for t in range(D_EDIT0, D_EDIT1):
        a = np.flatnonzero(B.W_BASE[t] > P.EPS)
        cand = np.array([i for i in a if i not in used])
        for i in erng.choice(cand, size=min(E, len(cand)), replace=False):
            sched[int(i)] = t; used.add(int(i))
    pb, _ = P.run(lambda t, C, l, w: B.X0, B.W_BASE, C0, r, lam, B.WARM, B.T)
    fn = B.edit_fn(sched, DELTA, "imitate", np.random.default_rng([seed, 7]))
    pe, _ = P.run(fn, B.W_BASE, C0, r, lam, B.WARM, B.T)
    return pb, pe, sched, lam


def ffill_at(pub, t):
    out = np.full(pub.shape[1], -1)
    for s in range(t + 1):
        m = pub[s] >= 0
        out[m] = pub[s][m]
    return out


def sid2_for(sid1):
    n = len(sid1)
    h = (np.arange(n, dtype=np.uint64) * np.uint64(2654435761) % np.uint64(2 ** 32) % np.uint64(M)).astype(np.int64)
    s2 = np.full(n, -1); used = {}
    for i in range(n):
        if sid1[i] < 0: continue
        u = used.setdefault(sid1[i], set()); c = h[i]
        while c in u: c = (c + 1) % M
        u.add(c); s2[i] = c
    return s2


# ---------- interactions ----------
def load_positives():
    b = pd.read_csv(DATA / "big_matrix.csv", usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
    b = b[b.watch_ratio >= 1.0]
    day = (pd.to_datetime(b.timestamp, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.normalize()
           - pd.Timestamp("2020-07-05", tz="Asia/Shanghai")).dt.days
    b = b.assign(day=day.values).sort_values(["user_id", "timestamp"], kind="stable")
    u = b.user_id.values; it = b.video_id.values.astype(np.int64); d = b.day.values
    start = np.zeros(len(u), np.int64)
    first_idx = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    start[first_idx] = first_idx
    start = np.maximum.accumulate(start)
    return u, it, d, start


def examples(d, start, lo, hi, codes_ok, it):
    j = np.flatnonzero((d >= lo) & (d <= hi) & (np.arange(len(d)) > start) & codes_ok[it])
    return j


def batch_hist(j, it, start, s1, s2):
    off = j[:, None] - HIST + np.arange(HIST)[None, :]
    valid = off >= start[j][:, None]
    off = np.where(valid, off, 0)
    items = it[off]
    h1 = np.where(valid, s1[items], K); h2 = np.where(valid, s2[items], M)
    h1 = np.where(h1 < 0, K, h1); h2 = np.where(h2 < 0, M, h2)
    return torch.as_tensor(h1, device=dev), torch.as_tensor(h2, device=dev)


# ---------- model ----------
class GR(nn.Module):
    def __init__(self, d=128, L=2, H=4):
        super().__init__()
        self.e1 = nn.Embedding(K + 1, d, padding_idx=K); self.e2 = nn.Embedding(M + 1, d, padding_idx=M)
        self.pos = nn.Embedding(HIST, d)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.out1 = nn.Linear(d, K); self.c1 = nn.Embedding(K, d); self.out2 = nn.Linear(d, M)
        self.norm = nn.LayerNorm(d)

    def encode(self, h1, h2):
        x = self.e1(h1) + self.e2(h2) + self.pos.weight[None]
        pad = h1 == K
        pad[:, -1] = False  # never mask every key (rows whose history has no coded item)
        return self.norm(self.enc(x, src_key_padding_mask=pad)[:, -1])

    def loss(self, h1, h2, y1, y2):
        h = self.encode(h1, h2)
        return F.cross_entropy(self.out1(h), y1) + F.cross_entropy(self.out2(h + self.c1(y1)), y2)

    @torch.no_grad()
    def scores(self, h1, h2, s1, s2):
        """exact constrained scores for all items with a code; s1,s2: [n] tensors (valid only)."""
        h = self.encode(h1, h2)
        lp1 = F.log_softmax(self.out1(h), -1)                       # [B,K]
        W2 = self.out2.weight[s2]; b2 = self.out2.bias[s2]           # [n,d],[n]
        const = (W2 * self.c1.weight[s1]).sum(1) + b2                 # [n]
        lg = h @ W2.T + const[None]                                   # [B,n]
        mx = torch.full((h.shape[0], K), -1e30, device=dev).scatter_reduce(1, s1.expand(h.shape[0], -1), lg, "amax")
        z = torch.zeros((h.shape[0], K), device=dev).scatter_add(1, s1.expand(h.shape[0], -1), torch.exp(lg - mx.gather(1, s1.expand(h.shape[0], -1))))
        lz = mx + torch.log(z.clamp_min(1e-30))
        return lp1.gather(1, s1.expand(h.shape[0], -1)) + lg - lz.gather(1, s1.expand(h.shape[0], -1))


def train(model, j_all, it, start, s1, s2, epochs, lr, seed, bs=1024):
    g = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for ep in range(epochs):
        order = g.permutation(j_all)
        for k in range(0, len(order), bs):
            j = order[k:k + bs]
            h1, h2 = batch_hist(j, it, start, s1, s2)
            y1 = torch.as_tensor(s1[it[j]], device=dev); y2 = torch.as_tensor(s2[it[j]], device=dev)
            loss = model.loss(h1, h2, y1, y2)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval()
    return float(loss)


@torch.no_grad()
def evaluate(model, j_all, it, start, s1, s2, bs=512):
    have = np.flatnonzero(s1 >= 0)
    ts1 = torch.as_tensor(s1[have], device=dev); ts2 = torch.as_tensor(s2[have], device=dev)
    pos_of = np.full(len(s1), -1); pos_of[have] = np.arange(len(have))
    hits = np.zeros(len(j_all), bool); ndcg = np.zeros(len(j_all))
    for k in range(0, len(j_all), bs):
        j = j_all[k:k + bs]
        h1, h2 = batch_hist(j, it, start, s1, s2)
        sc = model.scores(h1, h2, ts1, ts2)
        tgt = torch.as_tensor(pos_of[it[j]], device=dev)
        tsc = sc.gather(1, tgt[:, None])
        rank = (sc > tsc).sum(1).cpu().numpy()
        hits[k:k + bs] = rank < 10
        ndcg[k:k + bs] = np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    return hits, ndcg


def main(rule, seed):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    pb, pe, sched, lam = replay(rule, seed)
    c36 = ffill_at(pb, D_PRE); assert np.array_equal(c36, ffill_at(pe, D_PRE))
    cb, ce = ffill_at(pb, D_FT1), ffill_at(pe, D_FT1)
    s2_36, s2b, s2e = sid2_for(c36), sid2_for(cb), sid2_for(ce)
    u, it, d, start = load_positives()
    print(f"replay+load {time.time()-t0:.0f}s, lam={lam:.4f}", flush=True)

    j_pre = examples(d, start, 0, D_PRE, c36 >= 0, it)
    j_ft = examples(d, start, D_FT0, D_FT1, (cb >= 0) & (ce >= 0), it)
    j_ev = examples(d, start, D_EV0, D_EV1, (cb >= 0) & (ce >= 0), it)
    rng = np.random.default_rng(seed)
    if len(j_pre) > 2_000_000: j_pre = np.sort(rng.choice(j_pre, 2_000_000, replace=False))
    print(f"examples pre {len(j_pre)} ft {len(j_ft)} eval {len(j_ev)}", flush=True)

    model = GR().to(dev)
    lp = train(model, j_pre, it, start, c36, s2_36, epochs=2, lr=1e-3, seed=seed)
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"pretrained loss {lp:.3f} at {time.time()-t0:.0f}s", flush=True)

    res = {}
    for world, s1, s2 in (("base", cb, s2b), ("edit", ce, s2e)):
        model.load_state_dict(state0)
        res[f"stale_{world}"] = evaluate(model, j_ev, it, start, s1, s2)
        lf = train(model, j_ft, it, start, s1, s2, epochs=1, lr=5e-4, seed=seed + 1000)
        res[f"retrain_{world}"] = evaluate(model, j_ev, it, start, s1, s2)
        print(f"{world}: ft loss {lf:.3f}, stale R@10 {res[f'stale_{world}'][0].mean():.4f}, "
              f"retrain R@10 {res[f'retrain_{world}'][0].mean():.4f} at {time.time()-t0:.0f}s", flush=True)

    edited = np.zeros(len(cb), bool); edited[list(sched)] = True
    np.savez_compressed(OUT / f"{rule}_s{seed}.npz", user=u[j_ev], item=it[j_ev],
                        edited=edited, code_base=cb, code_edit=ce, code36=c36, sid2_base=s2b, sid2_edit=s2e,
                        **{f"{k}_hit": v[0] for k, v in res.items()}, **{f"{k}_ndcg": v[1] for k, v in res.items()})
    print("saved", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
