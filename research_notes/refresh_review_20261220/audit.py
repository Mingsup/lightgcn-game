"""Read existing summaries and reconstruct eligibility only. No model or centroid runs."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "refresh_ext" / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf8"))


def summarize():
    a = read("results_K64.json")
    r = [row["ratio"] for row in a if row["rule"] == "R1" and row["lam"] == .02
         and row["rate"] == .01 and row["delta"] == .3 and row["direction"] == "imitate"]
    print("A R1 .02 mean, bounds", np.mean(r), min(r), max(r))
    singles = read("diag_single.json")
    for name, row in singles.items():
        if name.startswith("R1 "):
            print(name.replace("λ", "lambda").replace("δ", "delta"),
                  row["dragged_mean"], row["self_rate"], row["drag_given_noself"])
    b = read("stage_b_K256_E40.json")
    cells = {(r["arm"], r["seed"]): r for r in b if r["world"] == "edit-imitate"}
    assert len(cells) == 30 and all(r["n_events"] == 1840 for r in cells.values())
    print("B arm / edited, unedited ever / edited, unedited rate / mean count ratio / unedited item-days / delta ever vs R0")
    for arm in ["R0", "R1-lo", "R1-hi", "R2-lo", "R2-hi", "R3"]:
        def col(name):
            return np.array([cells[arm, s][name] for s in range(5)])
        e, u = col("self_ever"), col("drag_ever")
        if arm != "R3":
            np.testing.assert_allclose(col("drag_ever_frac"), u * 1840 / (10728-1840))
        base = np.array([cells["R0", s]["drag_ever"] for s in range(5)])
        print(arm, round(e.mean()*1840, 1), round(u.mean()*1840, 1),
              round(e.mean(), 6), round(col("drag_ever_frac").mean(), 6),
              round(np.mean(u/e), 6), round(col("drag_iw").mean()*1840, 1),
              np.rint((u-base)*1840).astype(int))
    print("E40 R1-lo tail by K, intervention")
    for k in [64, 256]:
        rows = read(f"stage_b_K{k}_E40.json")
        for mode in ["edit-imitate", "edit-random", "shock-x10"]:
            sub = [r for r in rows if r["world"] == mode and r["arm"] == "R1-lo"]
            print(k, mode, len(sub), np.mean([r["tail_bias"] for r in sub]))


def eligibility():
    with np.load(ROOT / "local-data" / "kuairec" / "prep.npz") as data:
        p, show = data["present"], data["show"]
    assert p.shape == (63, 10728) and p.any(0).all() and np.all(show[~p] == 0)
    first = p.argmax(0)
    w = np.zeros_like(show, dtype=float)
    for t in range(len(show)):
        a = 1 + np.log10(np.maximum(show[t], 1))
        old = w[t-1]*.9
        w[t] = np.where(first == t, a, old + (1-.9)*a*(show[t] > 0))
    active = w > .25
    window = slice(10, 63)
    print("NumPy", np.__version__, "window active / no row but active / row but inactive",
          active[window].sum(), (active & ~p)[window].sum(), (p & ~active)[window].sum())
    print("Seed / edit without row / zero seven-day input / active edited-group days before own edit")
    for seed in range(5):
        rng = np.random.default_rng([seed, 40])
        t_edit = np.full(p.shape[1], len(p))
        no_row = ineffective = 0
        for t in range(10, 56):
            choices = np.flatnonzero(active[t] & (t_edit == len(p)))
            ids = rng.choice(choices, size=40, replace=False)
            t_edit[ids] = t
            no_row += (~p[t, ids]).sum()
            ineffective += (show[t:t+7, ids].sum(0) == 0).sum()
        ever = t_edit < len(p)
        assert ever.sum() == 1840
        at_risk = active[window] & ever
        prior = np.arange(10, len(p))[:, None] < t_edit
        print(seed, no_row, ineffective, (at_risk & prior).sum()/at_risk.sum())


def audit_coverage():
    # Count only the size of the available population, never hits or ranks.
    root = ROOT / "local-data" / "kuairec"
    with np.load(root / "prep.npz") as data:
        known = data["present"][:58].any(0)
    users, items, prior = set(), set(), set()
    counts = [0]*5
    total = 0
    with (root/"extracted"/"KuaiRec 2.0"/"data"/"big_matrix.csv").open(
            encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        assert next(reader)[-2:] == ["timestamp", "watch_ratio"]
        for r in reader:
            if not float(r[-1]) >= 1:
                continue
            # Local day since 2020-07-05 00:00 in Shanghai.
            day = int((float(r[-2])-1593878400)//86400)
            if day < 58:
                prior.add(r[0])
            elif day <= 62:
                total += 1
                if known[int(r[1])]:
                    counts[day-58] += 1
                    users.add(r[0])
                    items.add(r[1])
    assert users <= prior
    print("C d58-62 positives / known targets / daily / users / videos",
          total, sum(counts), counts, len(users), len(items))


def sample_sizes():
    # Read only IDs and cohort definitions. No retrieval outcomes.
    path = RESULTS / "stage_c" / "R1_s0.npz"
    if path.exists():
        with np.load(path) as z:
            i, u = z["item"], z["user"]
            a, b = z["code_base"], z["code_edit"]
            m = ~z["edited"][i] & (a[i] != b[i])
            print("C seed 0, eligible events/users/videos", len(i), len(set(u)), len(set(i)))
            print("C seed 0, unedited with SID1 difference",
                  m.sum(), len(set(u[m])), len(set(i[m])))


if __name__ == "__main__":
    summarize()
    eligibility()
    sample_sizes()
    if "--coverage" in sys.argv:
        audit_coverage()
