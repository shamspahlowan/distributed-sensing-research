"""Could a health prior help at all? Fuse saved Run B predictions four ways (no training).

A fleet's shared answer for a public cloud is the weighted mean of its robots' probabilities:
  equal          all robots weigh the same (FedDF)
  cloud_entropy  weight exp(-H / T), H = this robot's entropy on this cloud
  robot_entropy  weight exp(-mean H / T), one weight per robot from its mean entropy over all clouds
  drop_faulty    a perfect detector: only the healthy robots, equal weights
plus a ceiling, because a faulty robot can still be worth something and dropping it can cost accuracy:
  best_prior     one weight w in [0, 1] for all faulty robots, on top of equal or cloud_entropy
                 weights, picked per fleet with the true labels (no real method can do this)

T is one value per method for all fleets of a fault kind, picked with the labels: this favours the
entropy baselines, so a gap that remains is not an artefact of a badly tuned baseline.
Fleets: 3 robots with different seeds, 1 or 2 with the same fault; and 9 robots, 3 healthy + 6 with
random faults (seeds repeat there).
Score: accuracy of the fused answer on the public set. It stands in for the distilled student.

Run:  uv run python -m experiments.l1v2_fusion    (needs results/l1v2; writes results/l1v2_fusion.json)
"""

import json
from pathlib import Path

import numpy as np

from experiments.l1v2 import CORRUPTIONS, OUT, SEVERITIES, entropy

SEEDS = (0, 1, 2)
TEMPS = (3.0, 1.0, 0.3, 0.1, 0.03, 0.01)
PRIORS = np.linspace(0, 1, 11)
KINDS = {"long-standing": "faulty_model_faulty_P", "sudden": "clean_model_faulty_P"}
N_MIXED = 100


def softmax0(s):
    e = np.exp(s - s.max(0))
    return e / e.sum(0)


def acc(P, w, y):
    """P: robots x clouds x classes, w: robots x clouds (need not sum to 1)."""
    return float((np.einsum("rc,rck->ck", w, P).argmax(1) == y).mean())


def score(P, faulty, y):
    """Accuracy of every method for one fleet; faulty is a boolean per robot."""
    H = np.stack([entropy(p) for p in P])
    one = np.ones_like(H)
    out = {"equal": acc(P, one, y), "drop_faulty": acc(P, one * ~faulty[:, None], y)}
    bases = [one]
    for T in TEMPS:
        wc = softmax0(-H / T)
        out[f"cloud_entropy@{T}"] = acc(P, wc, y)
        out[f"robot_entropy@{T}"] = acc(P, softmax0(-H.mean(1, keepdims=True) / T) * one, y)
        bases.append(wc)
    out["best_prior"] = max(acc(P, b * np.where(faulty, w, 1.0)[:, None], y) for b in bases for w in PRIORS)
    return out


def main():
    clean = {s: np.load(OUT / f"clean_seed{s}.npz") for s in SEEDS}
    y, healthy = clean[0]["y"], {s: clean[s]["proba"] for s in SEEDS}
    rng = np.random.default_rng(0)
    res = {"healthy_single": float(np.mean([(p.argmax(1) == y).mean() for p in healthy.values()])),
           "healthy_3": acc(np.stack(list(healthy.values())), np.ones((3, len(y))), y), "fleets": []}
    for kind, row in KINDS.items():
        bad = {(c, v, s): np.load(OUT / f"{c}_s{v}_seed{s}.npz")[row].astype(np.float32)
               for c in CORRUPTIONS for v in SEVERITIES for s in SEEDS}
        for c in CORRUPTIONS:
            for v in SEVERITIES:
                for n_bad in (1, 2):
                    for s in SEEDS:  # s is the odd one out: the only faulty, or the only healthy robot
                        faulty = np.array([(t == s) == (n_bad == 1) for t in SEEDS])
                        P = np.stack([bad[c, v, t] if f else healthy[t] for t, f in zip(SEEDS, faulty)])
                        res["fleets"].append({"kind": kind, "fleet": f"{n_bad} of 3", "corruption": c, "severity": v,
                                              "odd_seed": s, "acc": score(P, faulty, y)})
        keys = list(bad)
        for i in range(N_MIXED):
            pick = [keys[j] for j in rng.choice(len(keys), 6, replace=False)]
            P = np.stack([*healthy.values(), *(bad[k] for k in pick)])
            res["fleets"].append({"kind": kind, "fleet": "6 of 9 mixed", "robots": pick,
                                  "acc": score(P, np.array([False] * 3 + [True] * 6), y)})
    res["best_T"] = {k: {m: max(TEMPS, key=lambda T: np.mean([f["acc"][f"{m}@{T}"] for f in res["fleets"] if f["kind"] == k]))
                         for m in ("cloud_entropy", "robot_entropy")} for k in KINDS}
    Path("results/l1v2_fusion.json").write_text(json.dumps(res, indent=1))
    report(res)


def report(res):
    print(f"one healthy robot {res['healthy_single']:.3f} | three healthy robots {res['healthy_3']:.3f} | T {res['best_T']}")
    print("gap = drop_faulty / best_prior minus the better entropy method, in accuracy points; ±: std over fleets")
    head = ("equal", "cloud_H", "robot_H", "drop", "ceiling", "gap_drop", "±", "gap_ceil", "±")
    print(f"{'':44}" + "".join(f"{h:>9}" for h in head))
    groups = {}
    for f in res["fleets"]:
        base = (f["kind"], f["fleet"])
        groups.setdefault((*base, "ALL"), []).append(f)
        if "corruption" in f:
            groups.setdefault((*base, f["corruption"]), []).append(f)
    for key, fs in groups.items():
        T = res["best_T"][key[0]]
        a = np.array([[f["acc"]["equal"], f["acc"][f"cloud_entropy@{T['cloud_entropy']}"], f["acc"][f"robot_entropy@{T['robot_entropy']}"],
                       f["acc"]["drop_faulty"], f["acc"]["best_prior"]] for f in fs])
        base = a[:, 1:3][:, a[:, 1:3].mean(0).argmax()]  # the better entropy method for this group
        g1, g2 = 100 * (a[:, 3] - base), 100 * (a[:, 4] - base)
        print(f"{' | '.join(key):44}" + "".join(f"{x:9.3f}" for x in a.mean(0)) + f"{g1.mean():9.2f}{g1.std():9.2f}{g2.mean():9.2f}{g2.std():9.2f}")


if __name__ == "__main__":
    # self-check: two confident, wrong faulty robots outvote a healthy one until they are dropped
    y0 = np.zeros(4, int)
    good, wrong = np.tile([0.8, 0.2], (4, 1)), np.tile([0.1, 0.9], (4, 1))
    r = score(np.stack([good, wrong, wrong]), np.array([False, True, True]), y0)
    assert r["equal"] == 0 and r["drop_faulty"] == 1 and r["best_prior"] == 1
    main()
