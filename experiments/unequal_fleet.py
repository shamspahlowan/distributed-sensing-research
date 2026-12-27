"""Unequal-fleet test: when robots hold different data, does knowing who is faulty beat entropy weighting?

Design and decision rule (fixed before the run): docs/unequal_fleet_design.md.
Five PointNets share the ModelNet40 training set through a Dirichlet split per class (FedDF; alpha
100 is almost equal, 0.1 very unequal). Every robot is trained once healthy and once per fault, so
any mix of healthy and faulty robots can be fused afterwards from the saved predictions.

Fault cases:
  sudden         healthy model, faulty sensor on the public set P
  long_standing  trained with the fault, faulty sensor on P
  file_P         trained with the fault, but P is a clean shared file

Run:  uv run python -m experiments.unequal_fleet            train, then analyse
Writes results/unequal_fleet/a<alpha>_seed<seed>_robot<k>_<healthy|fault>.npz (+ .pt for healthy
robots) and decision.json. Finished files are skipped, so a stopped run continues.
"""

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.l1v2 import BATCH, CORRUPTIONS, N_POINTS, RAYCAST, entropy
from experiments.l1v2_fusion import PRIORS, TEMPS, acc, softmax0
from lab import corruptions, modelnet
from lab.models import PointNet, device
from lab.train import fit, predict_proba

OUT = Path("results/unequal_fleet")
ROBOTS, ALPHAS, SEEDS = 5, (100, 1, 0.1), (0, 1, 2)
FAULTS = ("add_global", "dropout_local", "rotate", "lidar")
SEVERITY, SUDDEN_SEVERITIES = 5, (1, 3, 5)
EPOCHS = 50


def split(y, alpha, seed):
    """Index arrays, one per robot: each class is divided with proportions ~ Dirichlet(alpha)."""
    rng = np.random.default_rng([seed, int(alpha * 10)])
    parts = [[] for _ in range(ROBOTS)]
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        cuts = (np.cumsum(rng.dirichlet([alpha] * ROBOTS))[:-1] * len(idx)).astype(int)
        for part, piece in zip(parts, np.split(idx, cuts)):
            part.extend(piece)
    return [np.sort(np.array(p, dtype=int)) for p in parts]


def path(alpha, seed, k, state):
    return OUT / f"a{alpha}_seed{seed}_robot{k}_{state}.npz"


def main(epochs=EPOCHS, limit_h=float("inf")):
    """Train every robot. Returns False if it stopped early because limit_h hours had passed."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, X_te, y_te, classes = modelnet.load()
    X_tr, X_te, dev = X_tr[:, :N_POINTS], X_te[:, :N_POINTS], device()
    d = np.load(RAYCAST)
    lidar = {"train": d["lidar_train"], "test": d["lidar_test"]}

    def corrupt(name, severity, part, idx, seed, k):
        if name == "lidar":  # one precomputed scan per cloud
            return lidar[part][severity - 1][idx]
        X = (X_tr if part == "train" else X_te)[idx]
        rng = np.random.default_rng([seed, k, CORRUPTIONS.index(name), severity, part == "test"])
        return corruptions.corrupt(X, name, severity, rng)

    everything = np.arange(len(X_te))
    for seed in SEEDS:
        for alpha in ALPHAS:
            for k, idx in enumerate(split(y_tr, alpha, seed)):
                if len(idx) % BATCH == 1:  # batch norm cannot train on a last batch of one cloud
                    idx = idx[:-1]
                for state in ("healthy", *FAULTS):
                    out = path(alpha, seed, k, state)
                    if out.exists():
                        continue
                    if time.time() - t0 > limit_h * 3600:
                        print(f"STOPPED EARLY before {out.name}: attach this output and run again to continue")
                        return False
                    t1 = time.time()
                    X = X_tr[idx] if state == "healthy" else corrupt(state, SEVERITY, "train", idx, seed, k)
                    init = 100 * seed + k  # own initial weights per robot, same for its healthy and faulty version
                    torch.manual_seed(init)
                    model = fit(PointNet(len(classes)), X, y_tr[idx], dev, epochs=epochs, batch_size=BATCH, seed=init, log=lambda _: None)
                    views = {"clean": X_te}
                    if state == "healthy":
                        views |= {f"{f}_s{v}": corrupt(f, v, "test", everything, seed, k) for f in FAULTS for v in SUDDEN_SEVERITIES}
                        torch.save(model.state_dict(), out.with_suffix(".pt"))
                    else:
                        views["faulty"] = corrupt(state, SEVERITY, "test", everything, seed, k)
                    P = {v: predict_proba(model, Xv, dev, batch_size=64) for v, Xv in views.items()}
                    tmp = out.with_suffix(".tmp.npz")  # a cut-off write must not look finished
                    np.savez_compressed(tmp, y=y_te, idx=idx, **{f"P_{v}": p.astype(np.float16) for v, p in P.items()})
                    tmp.rename(out)
                    print(f"alpha {alpha} seed {seed} robot {k} {state}: {len(idx)} clouds, accuracy on clean P "
                          f"{(P['clean'].argmax(1) == y_te).mean():.3f} ({time.time() - t1:.0f}s, {(time.time() - t0) / 3600:.2f} h)", flush=True)
    return True


def score(P, faulty, y, sizes, h_before=None):
    """Accuracy of each method on one fleet, by '<method>@T'. 'known+<method>@T,w' knows the faulty robots and
    multiplies their weight by w: 0 removes them, but they may be the only ones who know some classes."""
    H = np.stack([entropy(p) for p in P]).astype(float)
    mean_h, one = H.mean(1, keepdims=True) + 0 * H, np.ones_like(H)
    weights = {"equal@": one}
    weights |= {f"{m}@{T}": softmax0(-h / T) for T in TEMPS for m, h in (("cloud_entropy", H), ("robot_entropy", mean_h))}
    out = {key: acc(P, w, y) for key, w in weights.items()}
    for key, base in weights.items():
        for w in PRIORS:
            prior = np.where(faulty, w, 1.0)[:, None] * base
            out[f"known+{key},{w:.1f}"] = acc(P, prior / np.maximum(prior.max(0), 1e-300), y)
    out["ceiling"] = max(v for k, v in out.items() if k.startswith("known"))  # w and T picked per fleet
    out["size"] = acc(P, one * sizes[:, None], y)
    if h_before is not None:
        for T in TEMPS:
            out[f"entropy_change@{T}"] = acc(P, softmax0(-(mean_h - h_before[:, None]) / T), y)
    return out


def fleets(alpha, seed):
    """Score every fleet with 1-3 faulty robots, for every fault, case and severity."""
    runs = {(k, s): dict(np.load(path(alpha, seed, k, s))) for k in range(ROBOTS) for s in ("healthy", *FAULTS)}
    get = lambda k, state, view: runs[k, state][f"P_{view}"].astype(np.float32)
    y, sizes = runs[0, "healthy"]["y"], np.array([len(runs[k, "healthy"]["idx"]) for k in range(ROBOTS)], float)
    good = [get(k, "healthy", "clean") for k in range(ROBOTS)]
    h_good = np.array([entropy(p).mean() for p in good])
    for f in FAULTS:
        cases = [("sudden", v, [get(k, "healthy", f"{f}_s{v}") for k in range(ROBOTS)]) for v in SUDDEN_SEVERITIES]
        cases += [("long_standing", SEVERITY, [get(k, f, "faulty") for k in range(ROBOTS)]),
                  ("file_P", SEVERITY, [get(k, f, "clean") for k in range(ROBOTS)])]
        for case, v, bad in cases:
            for n in (1, 2, 3):
                for who in combinations(range(ROBOTS), n):
                    faulty = np.isin(np.arange(ROBOTS), who)
                    P = np.stack([bad[k] if faulty[k] else good[k] for k in range(ROBOTS)])
                    h = np.array([entropy(p).mean() for p in P])
                    yield {"alpha": alpha, "seed": seed, "fault": f, "case": case, "severity": v, "n_bad": n, "who": who,
                           "entropy": h.tolist(), "false_alarm": bool(not faulty[h.argmax()]),
                           "acc": score(P, faulty, y, sizes, h_good if case == "sudden" else None)}


def decide(rows, n_bad=2):
    """Per alpha and case at severity 5: best method with a perfect detector minus best without, in points.
    One temperature (and one w) per method, alpha and case, picked with labels over all its fleets."""
    table = []
    for alpha in dict.fromkeys(r["alpha"] for r in rows):
        for case in ("sudden", "long_standing", "file_P"):
            cell = [r for r in rows if (r["alpha"], r["case"], r["severity"]) == (alpha, case, SEVERITY)]
            tuned = {}  # method -> its key with the best temperature
            for key in cell[0]["acc"]:
                m = key.split("@")[0]
                if m not in tuned or np.mean([r["acc"][key] for r in cell]) > np.mean([r["acc"][tuned[m]] for r in cell]):
                    tuned[m] = key
            judged = [r for r in cell if r["n_bad"] == n_bad]
            mean = {m: float(np.mean([r["acc"][key] for r in judged])) for m, key in tuned.items()}
            best = lambda known: max((m for m in mean if m != "ceiling" and m.startswith("known") == known), key=mean.get)
            a, b = best(True), best(False)
            gap = lambda rs: 100 * float(np.mean([r["acc"][tuned[a]] - r["acc"][tuned[b]] for r in rs]))
            one = [r for r in cell if r["n_bad"] == 1]
            table.append({"alpha": alpha, "case": case, "n_bad": n_bad, "gain": gap(judged), "with": tuned[a], "without": tuned[b],
                          "gain_per_seed": [gap([r for r in judged if r["seed"] == s]) for s in sorted({r["seed"] for r in judged})],
                          "gain_per_fault": {f: gap([r for r in judged if r["fault"] == f]) for f in FAULTS},
                          "ceiling_gain": 100 * (mean["ceiling"] - mean[b]), "accuracy": mean,
                          "false_alarm": float(np.mean([r["false_alarm"] for r in one]))})
    return table


def verdict(table):
    judged = [t for t in table if t["alpha"] != 100 and t["n_bad"] == 2]
    if any(t["gain"] >= 1 and min(t["gain_per_seed"]) > 0 for t in judged):
        return "GO"
    return "STOP" if all(t["gain"] < 0.5 for t in judged) else "ADD 2 SEEDS"


def analyse(alphas=ALPHAS, seeds=SEEDS):
    rows = [r for a in alphas for s in seeds for r in fleets(a, s)]
    table = [t for n in (1, 2, 3) for t in decide(rows, n)]
    (OUT / "decision.json").write_text(json.dumps({"verdict": verdict(table), "table": table, "fleets": rows}))
    for t in table:
        print(f"\nalpha {t['alpha']} | {t['case']} | {t['n_bad']} of {ROBOTS} faulty: GAIN {t['gain']:+.2f} points "
              f"({t['with']} vs {t['without']}), per seed {[round(g, 2) for g in t['gain_per_seed']]}, ceiling {t['ceiling_gain']:+.2f}")
        print("   per fault", {f: round(g, 2) for f, g in t["gain_per_fault"].items()}, f"| false alarms with 1 faulty {t['false_alarm']:.2f}")
        print("   accuracy", {m: round(v, 3) for m, v in t["accuracy"].items()})
    print("\nmean entropy of healthy robots, per robot:")
    for a in alphas:
        for s in seeds:
            print(f"  alpha {a} seed {s}", [round(float(entropy(np.load(path(a, s, k, 'healthy'))['P_clean'].astype(np.float32)).mean()), 3) for k in range(ROBOTS)])
    print("\nVERDICT (2 of 5 faulty, alpha 1 and 0.1):", verdict(table))


def self_check():
    y = np.repeat(np.arange(4), 50)
    for a in ALPHAS:
        assert (np.sort(np.concatenate(split(y, a, 0))) == np.arange(200)).all()  # every cloud goes to exactly one robot
    good, bad = np.tile([0.6, 0.4], (4, 1)), np.tile([0.01, 0.99], (4, 1))  # healthy but unsure; faulty and sure
    r = score(np.stack([good, good, bad]), np.array([False, False, True]), np.zeros(4, int), np.ones(3))
    assert r["equal@"] == 0 and r["robot_entropy@0.1"] == 0 and r["known+equal@,0.0"] == 1 and r["known+robot_entropy@0.01,0.0"] == 1
    assert r["known+equal@,1.0"] == 0
    cell = lambda g, s: {"alpha": 1, "n_bad": 2, "gain": g, "gain_per_seed": s}
    assert [verdict([cell(*c)]) for c in ((1.2, [1, 1]), (0.2, [0, 0]), (1.2, [3, -0.6]), (0.7, [1, 0.4]))] == ["GO", "STOP", "ADD 2 SEEDS", "ADD 2 SEEDS"]


if __name__ == "__main__":
    self_check()
    if main():
        analyse()
