"""C1 only. Identify stale-model comparisons with identical encoder inputs."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "local-data" / "kuairec" / "extracted" / "KuaiRec 2.0" / "data"
RESULTS = ROOT / "refresh_ext" / "results" / "stage_c"


def history_index():
    # Replicate stage_c.load_positives using the same timestamp and stable order.
    with (DATA / "big_matrix.csv").open(encoding="utf8", newline="") as src:
        rows = csv.reader(src)
        assert next(rows)[-2:] == ["timestamp", "watch_ratio"]
        a = np.fromiter(((int(r[0]), int(r[1]), float(r[-2]))
                         for r in rows if float(r[-1]) >= 1.0),
                        dtype=[("user", "i4"), ("item", "i4"), ("ts", "f8")])
    a = a[np.lexsort((a["ts"], a["user"]))]
    users, items = a["user"], a["item"]
    day = (a["ts"]-1593878400)//86400
    start = np.maximum.accumulate(np.where(np.r_[True, users[1:] != users[:-1]],
                                           np.arange(len(users)), 0))
    return users, items, day, start


def compare(data, z):
    users, items, day, start = data
    cb, ce = z["code_base"], z["code_edit"]
    sb, se = z["sid2_base"], z["sid2_edit"]
    assert np.array_equal(cb >= 0, ce >= 0)
    changed = (cb != ce) | (sb != se)
    rows = np.flatnonzero((day >= 58) & (day <= 62) &
                          (cb[items] >= 0) & (np.arange(len(items)) > start))
    assert np.array_equal(z["item"], items[rows]) and np.array_equal(z["user"], users[rows])
    # Prefix-sum excludes the current target; includes prior events with
    # missing SID in the 50-slot window, as the training code does.
    count = np.r_[0, np.cumsum(changed[items])]
    same_h = (count[rows] == count[np.maximum(start[rows], rows-50)])
    i = items[rows]
    stable = ~z["edited"][i] & ~changed[i]
    # Identical member IDs and SID2s within this target's SID1 bucket
    # imply identical normalizer for identical h (up to rounding).
    different_buckets = np.unique(np.r_[cb[changed], ce[changed]])
    same_bucket = ~np.isin(cb[i], different_buckets)
    x, y = z["stale_base_hit"], z["stale_edit_hit"]
    groups = {"stable": stable, "stable_same_h": stable & same_h,
              "stable_changed_h": stable & ~same_h,
              "stable_same_h_and_bucket": stable & same_h & same_bucket,
              "video8800_same_h": stable & (i == 8800) & same_h,
              "video8800_changed_h": stable & (i == 8800) & ~same_h,
              "changed_sid1_same_h": ~z["edited"][i] & (cb[i] != ce[i]) & same_h}
    return {name: np.array([m.sum(), x[m].sum(), y[m].sum(), (x[m] ^ y[m]).sum()])
            for name, m in groups.items()}


if __name__ == "__main__":
    logs = history_index()
    results = []
    for seed in range(5):
        with np.load(RESULTS / f"R1_s{seed}.npz") as z:
            results.append(compare(logs, dict(z)))
    print("Group | [events, base hits, edit hits, flips] | hit change by seed")
    for group in results[0]:
        a = np.array([r[group] for r in results])
        print(group, a.sum(axis=0), a[:, 2]-a[:, 1])
