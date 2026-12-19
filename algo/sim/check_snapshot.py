"""Additional diagnostics after S0. No selection, tuning or training."""
from inputs import CACHE, HERE, FOLDS, encoder, load, plan_hash
from game import Game
from outcomes import exposure, utility
from preference import Preference
import csv
import numpy as np


def double_check(tr, F, z0):
    # Use the original fitted IDs, content and utility API. Repeat the
    # propagation and optimization in float64 for one pre-existing pair.
    with (HERE / "results" / "scenarios.csv").open(encoding="utf8") as f:
        rows = {r["method"]: r for r in csv.DictReader(f)
                if r["fold"] == "1" and r["seed"] == "17" and r["market"] == "full"
                and r["tier"] == "mid" and r["order"] == "sync"}
    with np.load(CACHE / "u1_s17.npz", allow_pickle=False) as data:
        assert data["plan"].item() == plan_hash()
        np.testing.assert_array_equal(data["content"], z0 @ encoder())
        n = len(tr)
        emb = F @ data["early"].astype(float) + F[:, n:] @ data["content"].astype(float)
    pref = Preference(tr, z0)
    degree = (tr >= 4).sum(0)
    b = np.sqrt(degree / degree.sum())
    for name, W in (("B0", F[:n, n:]), ("B1", None)):
        ref = rows[name]
        game = Game(emb[:n], emb[n:], W, F[n:, n:], encoder().astype(float),
                    tr > 0, degree >= 5, float(ref["cost"]), float(ref["step"]))
        x, (_, _, scores, prob), trace, ok = game.run()
        assert ok and len(trace) == int(ref["rounds"])
        linear, rff = pref.values(z0+x, np.arange(n))
        metrics = exposure(scores, prob, tr > 0, z0+x, z0, degree >= 5, game.cost, b)
        print(name, "sweeps", len(trace))
        for k, v in (("U", utility(prob, linear)), ("rff", utility(prob, rff)),
                     ("top10_hhi", metrics["top10_hhi"])):
            print(k, "double minus exported", v - float(ref[k]))
            np.testing.assert_allclose(v, float(ref[k]), rtol=0, atol=2e-6)


if __name__ == "__main__":
    diagonal = []
    for fold in FOLDS:
        tr, _, F, z0 = load(fold)
        active = (tr >= 4).sum(0) >= 5
        diagonal.append(float(F.diagonal()[len(tr):][active].mean()))
        if fold == 1:
            double_check(tr, F.astype(float), z0)
    print("B1 mean M_ii over active items by split", diagonal)
    print("Equal-weight mean", np.mean(diagonal))
