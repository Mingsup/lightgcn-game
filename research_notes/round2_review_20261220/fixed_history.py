"""Fixed-input diagnostics on saved C2 predictions only. No training."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_notes" / "stage_c_review_20261220"))
from check_history import history_index


def repeat_check(logs, z):
    users, items, days, _ = logs
    use = (users == 4247) & (days == 61)
    assert use.sum() == 694 and np.all(items[use] == 6245)
    eval_ids = np.flatnonzero((z["user"] == 4247) & (z["item"] == 6245))
    assert len(eval_ids) == 694
    ids = eval_ids[50:]
    np.testing.assert_allclose(z["common_H_retrain_ndcg"][ids], 1 / np.log2(11))
    assert not z["common_A_retrain_hit"][ids].any()
    print("Same input, seed4, 6245 rank10 to miss:", len(ids))


def recovery_k0(logs, z):
    users, items, days, start = logs
    sel = np.flatnonzero((days == 58) & (z["code_base"][items] >= 0) &
                         (np.arange(len(items)) > start))
    i = items[sel]
    assert np.array_equal(i, z["item_k0"]) and np.array_equal(users[sel], z["user_k0"])
    moved = z["moved"]
    count = np.r_[0, np.cumsum(moved[items])]
    fixed = count[sel] == count[np.maximum(start[sel], sel-50)]
    x, y = z["N_k0"], z["M_k0"]
    return np.array([[mask.sum(), x[mask].sum(), y[mask].sum()] for mask in
                     (moved[i] & fixed, moved[i] & ~fixed, ~moved[i] & fixed, ~moved[i] & ~fixed)])


def compare(logs, z, scheme, before, after):
    users, items, days, start = logs
    a, b = z["code_hyb" if before == "H" else "code_base"], z["code_edit"]
    assert np.array_equal(a >= 0, b >= 0)
    changes = a != b
    if scheme == "orig":
        changes |= z["sid2_base"] != z["sid2_edit"]
    x, y = (z[f"{scheme}_{v}_stale_hit"] for v in (before, after))
    idx = np.flatnonzero((days >= 58) & (days <= 62) &
                         (a[items] >= 0) & (np.arange(len(items)) > start))
    i = items[idx]
    assert np.array_equal(z["item"], i) and np.array_equal(z["user"], users[idx])
    count = np.r_[0, np.cumsum(changes[items])]
    fixed = count[idx] == count[np.maximum(start[idx], idx-50)]
    untouched = ~np.isin(a[i], np.unique(np.r_[a[changes], b[changes]]))
    stable = ~z["edited"][i] & ~changes[i]
    rows = {}
    for name, mask in dict(stable=stable, same_hist=stable & fixed,
                           same_hist_bucket=stable & fixed & untouched,
                           diff_hist=stable & ~fixed, video8800=stable & (i == 8800),
                           same_hist_diff_bucket=stable & fixed & ~untouched,
                           same_hist_diff_bucket_no8800=stable & fixed & ~untouched & (i != 8800)).items():
        rows[name] = np.array([mask.sum(), x[mask].sum(), y[mask].sum(), (x[mask] ^ y[mask]).sum()])
    return rows


if __name__ == "__main__":
    logs = history_index()
    zlist = [dict(np.load(ROOT / f"refresh_ext/results/stage_c2/R1_s{s}.npz")) for s in range(5)]
    repeat_check(logs, zlist[4])
    r = [recovery_k0(logs, dict(np.load(ROOT / f"refresh_ext/results/recover/s{s}.npz"))) for s in range(5)]
    print("Recovery k0 N/M, moved fixed/changed history, others fixed/changed history", np.sum(r, axis=0))
    for scheme, before in (("orig", "N"), ("common", "N"), ("common", "H")):
        print(scheme, before, "-> A stale, [requests, before, after, flips], net by seed")
        results = [compare(logs, z, scheme, before, "A") for z in zlist]
        for name in results[0]:
            r = np.array([res[name] for res in results])
            print(name, r.sum(0).tolist(), (r[:, 2]-r[:, 1]).tolist())
