"""Two follow-up checks on the saved Run B predictions (no training).

1. Can a robot's MEAN entropy over many public clouds expose a fault that per-cloud entropy hides?
   Draw n clouds, average the entropy of a faulty robot and of a healthy robot with another seed,
   and count how often the faulty one is higher (0.5 = cannot tell, 1.0 = always).
2. Is the faulty robot confidently wrong? Share of all clouds that are wrong with max prob > 0.9,
   mean confidence on wrong clouds, and how well entropy separates its own wrong from right answers.

Faulty and healthy robots always have different seeds, as two real robots would.
Run:  uv run python -m experiments.l1v2_checks     (needs results/l1v2; writes results/l1v2_checks.json)
"""

import json
from pathlib import Path

import numpy as np

from experiments.l1v2 import CORRUPTIONS, OUT, SEVERITIES, auroc, entropy

SEEDS = (0, 1, 2)
SIZES = (1, 10, 100, 1000)
DRAWS = 2000
HIGH = 0.9


def robot_auroc(h_fault, h_healthy, n, rng):
    """P(mean entropy of the faulty robot > the healthy one's) on the same n random clouds."""
    idx = rng.integers(0, len(h_fault), (DRAWS, n))
    a, b = h_fault[idx].mean(1), h_healthy[idx].mean(1)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def wrongness(p, y):
    conf, wrong = p.max(1), p.argmax(1) != y
    h = entropy(p)
    return {"wrong": float(wrong.mean()), "confidently_wrong": float((wrong & (conf > HIGH)).mean()),
            "conf_when_wrong": float(conf[wrong].mean()), "auroc_error": auroc(h[wrong], h[~wrong])}


def check(robots, healthy, y, rng):
    """robots, healthy: {seed: probabilities}. Mean over seeds (and over ordered seed pairs)."""
    hf, hh = ({s: entropy(p) for s, p in d.items()} for d in (robots, healthy))
    pairs = [(s, t) for s in SEEDS for t in SEEDS if s != t]
    out = {f"mean_entropy_auroc_n{n}": float(np.mean([robot_auroc(hf[s], hh[t], n, rng) for s, t in pairs])) for n in SIZES}
    out["mean_entropy"] = float(np.mean([h.mean() for h in hf.values()]))
    out["mean_entropy_per_seed"] = [float(h.mean()) for h in hf.values()]
    w = [wrongness(p, y) for p in robots.values()]
    return out | {k: float(np.mean([r[k] for r in w])) for k in w[0]}


def main():
    rng = np.random.default_rng(0)
    clean = {s: np.load(OUT / f"clean_seed{s}.npz") for s in SEEDS}
    y, healthy = clean[0]["y"], {s: clean[s]["proba"] for s in SEEDS}
    assert all((clean[s]["y"] == y).all() for s in SEEDS)
    res = {"healthy": check(healthy, healthy, y, rng)}
    for row in ("faulty_model_faulty_P", "clean_model_faulty_P"):
        for c in CORRUPTIONS:
            for v in SEVERITIES:
                p = {s: np.load(OUT / f"{c}_s{v}_seed{s}.npz")[row].astype(np.float32) for s in SEEDS}
                res[f"{row}/{c}/s{v}"] = check(p, healthy, y, rng)
    Path("results/l1v2_checks.json").write_text(json.dumps(res, indent=2))
    cols = [f"mean_entropy_auroc_n{n}" for n in SIZES] + ["mean_entropy", "wrong", "confidently_wrong", "conf_when_wrong", "auroc_error"]
    print(f"{'':38}" + "".join(f"{h:>9}" for h in ("n=1", "n=10", "n=100", "n=1000", "entropy", "wrong", "confwrong", "conf|wr", "err auc")))
    for k, r in res.items():
        print(f"{k:38}" + "".join(f"{r[c]:9.3f}" for c in cols))


if __name__ == "__main__":
    # self-check: a robot with uniformly higher entropy is always caught, an identical one never is
    h = np.random.default_rng(1).random(500)
    assert robot_auroc(h + 1, h, 10, np.random.default_rng(0)) == 1 and robot_auroc(h, h, 10, np.random.default_rng(0)) == 0.5
    main()
