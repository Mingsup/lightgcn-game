"""Train and cache S0 snapshots serially. Resume at the first missing pair."""
import os

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from inputs import CACHE, encoder, load, plan_hash
from trainer import cu, train_pair


FOLDS = range(1, 6)
SEEDS = (17, 29, 43)
TABLES = ('raw', 'early', 'late', 'mf')


def _valid(path, rows, content, plan):
    """Check every table, including CRC reads, before trusting a checkpoint."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if data['plan'].item() != plan or not data['gpu'].item():
                return False
            if not np.array_equal(data['content'], content):
                return False
            for key in TABLES:
                x = data[key]
                if x.shape != (rows, 32) or x.dtype != np.float32 or not np.isfinite(x).all():
                    return False
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return False
    return True


def _save(path, rows, content, plan, **snapshots):
    # Keep the file on the same volume, and close it before replacing on Windows.
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez(tmp, content=content, plan=plan, **snapshots)
        if not _valid(tmp, rows, content, plan):
            raise ValueError(f'Invalid snapshots for {path.name}')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _mf(train, seed):
    # Replaying sample with the same seed gives the first 140 paired batches.
    batch = cu.sample(train, seed, 140)
    gpu = cu.Device()
    try:
        identity = np.eye(sum(train.shape), dtype=np.float32)
        return cu.fit(gpu, identity, batch, (140,))[0][140]
    finally:
        gpu.close()


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    plan = plan_hash()
    print(f'plan SHA-256 {plan}', flush=True)
    H = encoder()
    total = len(FOLDS) * len(SEEDS)
    start = perf_counter()
    for index, fold in enumerate(FOLDS):
        tr, _, F, z0 = load(fold)
        rows = sum(tr.shape)
        content = z0 @ H
        for j, seed in enumerate(SEEDS, 1):
            path = CACHE / f'u{fold}_s{seed}.npz'
            label = f'[{index * len(SEEDS) + j}/{total}] {path.name}'
            if plan_hash() != plan:
                raise RuntimeError('S0 plan changed while preparing snapshots')
            if _valid(path, rows, content, plan):
                print(label, 'verified existing cache', flush=True)
                continue
            print(label, 'training raw, early and late', flush=True)
            t = perf_counter()
            raw, early, late, gpu = train_pair(F, tr, content, seed, 280)
            mf = _mf(tr, seed)
            _save(path, rows, content, plan, raw=raw, early=early, late=late, mf=mf, gpu=gpu)
            print(label, gpu, f'saved in {perf_counter()-t:.1f}s', flush=True)
    print(f'{total} checkpoints ready in {perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
