"""Validate the fixed design, publish tidy records, and compute paired differences."""
from inputs import CACHE, HERE, FOLDS, SEEDS, plan_hash, ZIP_SHA
from run import COSTS, METHODS
from game import TOL, LIMIT
import csv
import json
import platform
import numpy as np

OUT = HERE / 'results'
MODES = (("full", "sync"), ("panel", "sync"), ("panel", "random"))
KEY = ("fold", "seed", "market", "order", "tier", "method")
METRICS = ("U", "rff", "hhi", "top10_hhi", "coverage", "pay_median", "pay_gini",
           "pay_negative", "degree_energy", "edit_sq", "budget_share", "gaming",
           "improved", "reallocation", "content", "rounds", "residual")


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(diffs):
    d = np.asarray(diffs, dtype=float).reshape(len(FOLDS), len(SEEDS))
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite paired difference")
    folds = d.mean(axis=1)
    sds = d.std(axis=1, ddof=1)
    avg = float(folds.mean())
    return dict(delta=avg, seed_rms=float(np.sqrt(np.mean(sds**2))),
                fold_sd=float(folds.std(ddof=1)),
                same_sign=int((avg*folds > 0).sum()), positive_pairs=int((d > 0).sum()),
                **{f"u{j}": float(v) for j, v in zip(FOLDS, folds)},
                **{f"sd{j}": float(v) for j, v in zip(FOLDS, sds)})


def means(rows, keys):
    return {k: float(np.mean([x[k] for x in rows])) for k in keys}


def read():
    plan = plan_hash()
    static, validation, rows, trajectories = [], [], {}, []
    devices = set()
    for f in FOLDS:
        for s in SEEDS:
            source = CACHE / f"u{f}_s{s}.json"
            obj = json.loads(source.read_text(encoding="utf8"))
            assert (obj["fold"], obj["seed"], obj["plan"]) == (f, s, plan)
            devices.add(obj["gpu"])
            obs = dict(fold=f, train=obj["train_count"], validation=obj["valid_count"],
                       ranking_users=obj["rank_users"], **obj["rmse"])
            if s == SEEDS[0]:
                validation.append(obs)
            else:
                assert obs == validation[-1]
            ranks = obj["ranks"]
            assert ranks["B0"] == ranks["B1"] == ranks["B3"]
            for method, scores in ranks.items():
                static.append(dict(fold=f, seed=s, method=method, **scores))
            assert len(obj["rows"]) == 36
            for r in obj["rows"]:
                assert (r["fold"], r["seed"]) == (f, s)
                key = tuple(r[k] for k in KEY)
                assert key not in rows
                trace = r.pop("trace")
                assert len(trace) == r["rounds"] <= LIMIT
                assert trace[-1][1] == r["residual"]
                assert r["converged"] == all(t[1] < TOL for t in trace[-2:])
                assert r["converged"] or len(trace) == LIMIT
                assert r["cycle"] == any(t[3] for t in trace)
                for j, (t, resid, step, lag) in enumerate(trace, 1):
                    assert t == j
                    trajectories.append(dict(zip(KEY, key), sweep=t, residual=resid,
                                             displacement=step, cycle_lag=lag))
                initial = r.pop("initial")
                r.update({"start_"+k: v for k, v in initial.items()})
                assert abs(r["U"]-r["start_U"]-r["content"]-r["reallocation"]) < 1e-6
                assert 0 <= r["n_gaming"] <= r["n_score_up"] <= r["n_visible"]
                r["gaming"] = r["n_gaming"]/r["n_score_up"]
                r["improved"] = r["n_improve"]/r["n_visible"]
                rows[key] = r
    assert len(rows) == 540 and len(static) == 105
    return rows, static, validation, trajectories, sorted(devices)


def main():
    data, static, validation, trajectories, devices = read()
    all_rows = list(data.values())
    aggregates, diffs = [], []
    for market, order in MODES:
        for tier in COSTS:
            mode = dict(market=market, order=order, tier=tier)

            def group(method, schedule=order):
                return [data[f, s, market, schedule, tier, method] for f in FOLDS for s in SEEDS]

            ref = group("B1")
            for name in METHODS:
                rows = group(name)
                if name in ("B0", "B3"):
                    for r, b in zip(rows, ref):
                        assert all(r[k] == b[k] for k in r if k.startswith("start_"))
                initial = [k for k in rows[0] if k.startswith("start_")]
                aggregates.append(dict(**mode, method=name, **means(rows, list(METRICS)+initial),
                                       converged=sum(r["converged"] for r in rows),
                                       cycles=sum(r["cycle"] for r in rows)))
                for k in METRICS:
                    def add(reference, other):
                        ds = [a[k]-v for a, v in zip(rows, other)]
                        diffs.append(dict(**mode, method=name, reference=reference,
                                          metric=k, **paired(ds)))
                    if name != "B1":
                        add("B1", [r[k] for r in ref])
                    if "start_"+k in rows[0]:
                        add("initial", [r["start_"+k] for r in rows])
                    if order == "random":
                        add("sync", [r[k] for r in group(name, "sync")])

    def main_diff(metric):
        return next(d for d in diffs if d["market"] == "full" and d["tier"] == "mid"
                    and d["method"] == "B0" and d["reference"] == "B1" and d["metric"] == metric)

    primary, secondary = main_diff("U"), main_diff("rff")
    accuracy, rank_diffs = {}, []
    raw = [r for r in static if r["method"] == "raw"]
    for name in (*METHODS, "raw", "EASE", "MF"):
        rows = [r for r in static if r["method"] == name]
        accuracy[name] = means(rows, ("ndcg10", "recall10"))
        for k in accuracy[name]:
            diff = paired([a[k]-b[k] for a, b in zip(rows, raw)])
            rank_diffs.append(dict(method=name, reference="raw", metric=k, **diff))
    acc_delta = {d["metric"]: d["delta"] for d in rank_diffs if d["method"] == "B0"}
    screen = abs(primary["delta"]) > primary["seed_rms"] and primary["same_sign"] >= 4
    summary = dict(plan_sha256=plan_hash(), archive_sha256=ZIP_SHA, devices=devices,
                   python=platform.python_version(), numpy=np.__version__,
                   primary=primary, passes_dynamic_screen=screen, secondary=secondary,
                   opposite_sign=primary["delta"]*secondary["delta"] < 0,
                   accuracy=accuracy, accuracy_delta=acc_delta,
                   passes_accuracy=all(v >= -.005 for v in acc_delta.values()),
                   rmse=means(validation, ("mean", "linear", "rff")),
                   scenarios=len(all_rows), sweeps=len(trajectories),
                   reached_tolerance=sum(r["converged"] for r in all_rows),
                   hit_limit=sum(r["rounds"] == LIMIT for r in all_rows),
                   suspected_cycle=sum(r["cycle"] for r in all_rows))
    OUT.mkdir(exist_ok=True)
    for name, table in (("static", static), ("validation", validation), ("scenarios", all_rows),
                        ("rounds", trajectories), ("averages", aggregates), ("paired", diffs),
                        ("static_paired", rank_diffs)):
        write_csv(name+".csv", table)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (OUT / "summary.json").write_text(report+"\n", encoding="utf8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
