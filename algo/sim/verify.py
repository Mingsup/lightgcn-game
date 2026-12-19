"""Recompute the S0 screen from exported CSVs only. Python standard library."""
import csv
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
IDS = tuple(product(range(1, 6), (17, 29, 43)))
MODES = ("full sync", "panel sync", "panel random")


def read(name):
    with (OUT / (name+".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def key(r):
    return (int(r["fold"]), int(r["seed"]), r["market"]+" "+r["order"],
            r["tier"], r["method"])


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    plan = (HERE / "plan.md").read_text(encoding="utf8")
    assert hashlib.sha256(plan.encode()).hexdigest() == summary["plan_sha256"]
    paths = defaultdict(list)
    for r in read("rounds"):
        paths[key(r)].append(r)
    rows = {}
    for r in read("scenarios"):
        k = key(r)
        assert k not in rows
        rows[k] = r
        path = paths[k]
        assert [int(t["sweep"]) for t in path] == list(range(1, int(r["rounds"])+1))
        assert 2 <= len(path) <= 50
        early = [float(t["residual"]) < .0001 for t in path]
        assert not any(early[t-1] and early[t] for t in range(1, len(path)-1))
        assert (r["converged"] == "True") == all(early[-2:])
        assert r["converged"] == "True" or len(path) == 50
        assert (r["cycle"] == "True") == any(int(t["cycle_lag"]) for t in path)
        close(float(r["residual"]), float(path[-1]["residual"]))
        gap = float(r["U"])-float(r["start_U"])-float(r["reallocation"])-float(r["content"])
        assert abs(gap) < 1e-6
    expected = {(*pair, mode, tier, b) for pair, mode, tier, b in
                product(IDS, MODES, ("low", "mid", "high"), ("B0", "B1", "B2", "B3"))}
    assert set(rows) == set(paths) == expected
    assert len(rows) == summary["scenarios"]
    assert sum(map(len, paths.values())) == summary["sweeps"]
    assert sum(r["converged"] == "True" for r in rows.values()) == summary["reached_tolerance"]
    assert sum(r["cycle"] == "True" for r in rows.values()) == summary["suspected_cycle"]
    assert sum(len(p) == 50 for p in paths.values()) == summary["hit_limit"]
    for metric, field in (("U", "primary"), ("rff", "secondary")):
        folds = defaultdict(list)
        for f, s in IDS:
            k = (f, s, "full sync", "mid")
            a, b = rows[k+("B0",)], rows[k+("B1",)]
            close(float(a["start_"+metric]), float(b["start_"+metric]))
            folds[f].append(float(a[metric])-float(b[metric]))
        checks = summary[field]
        for f, values in folds.items():
            close(mean(values), checks["u"+str(f)])
            close(stdev(values), checks["sd"+str(f)])
        avgs = [mean(d) for d in folds.values()]
        delta = mean(avgs)
        noise = math.sqrt(mean(stdev(d)**2 for d in folds.values()))
        same = sum(d*delta > 0 for d in avgs)
        close(delta, checks["delta"])
        close(noise, checks["seed_rms"])
        close(stdev(avgs), checks["fold_sd"])
        assert same == checks["same_sign"]
        if field == "primary":
            assert (abs(delta) > noise and same >= 4) == summary["passes_dynamic_screen"]
        print(f"{metric} delta={delta:+.10f} seed_rms={noise:.10f} same={same}/5")
    ranks = {(int(r["fold"]), int(r["seed"]), r["method"]): r for r in read("static")}
    assert len(ranks) == 105
    gains = []
    for metric in ("ndcg10", "recall10"):
        gains.append(mean(float(ranks[f, s, "B0"][metric])-float(ranks[f, s, "raw"][metric])
                          for f, s in IDS))
        close(gains[-1], summary["accuracy_delta"][metric])
    assert (min(gains) >= -.005) == summary["passes_accuracy"]
    print("Verified plan, 540 trajectories, utility decomposition, pairing and both screens.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    main()
