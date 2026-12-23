"""L1 v2: how far does each published sensor corruption reach the predictions a robot shares,
and can the robot's own uncertainty see it?

Corruptions: the 7 of ModelNet-C (lab/corruptions.py) and ModelNet40-C's occlusion and LiDAR
(lab/raycast.py, precomputed by Run A), each at severity 1..5 (a viewing sector for occlusion
and LiDAR). For every corruption, severity and seed we train a faulty PointNet on corrupted
training clouds and score four rows on the public set P (ModelNet40 test split; labels only for
scoring):
  clean_model_clean_P    the healthy reference robot
  clean_model_faulty_P   sudden fault: the sensor broke after training
  faulty_model_clean_P   repaired sensor: learned with the fault, sees clean clouds now
  faulty_model_faulty_P  long-standing fault: the realistic faulty fleet member

Metrics per row (all but accuracy use only what a robot shares):
  accuracy, confidence (mean max prob), entropy (mean)
  agreement   top-1 agreement with the reference robot (same seed)
  kl          mean KL(reference || row): how far the shared distributions move
  auroc_entropy  how well per-cloud entropy separates this row from the healthy reference
                 robot (0.5 = indistinguishable, 1.0 = this row always more uncertain)
The agreement floor (two healthy robots, different seeds) comes from floor(), not from a fault.

Run:  uv run python -m experiments.l1v2 [seed] [epochs]   (all corruptions and severities)
Writes results/l1v2/<corruption>_s<severity>_seed<seed>.json (+ .npz with the four rows'
probabilities, float16) and results/l1v2/clean_seed<seed>.{pt,npz}. Finished files are skipped,
so a run that stops can be restarted.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lab import corruptions, modelnet
from lab.models import PointNet, device
from lab.train import fit, predict_proba

OUT = Path("results/l1v2")
RAYCAST = Path("data/modelnet40_raycast.npz")
N_POINTS = 1024  # the first 1024 of the 2048 cached points (stored in random order)
EPOCHS = 20
BATCH = 32
CORRUPTIONS = list(corruptions.CORRUPTIONS) + ["occlusion", "lidar"]
SEVERITIES = [1, 2, 3, 4, 5]


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(1)


def auroc(pos, neg):
    """P(a random pos score > a random neg score), ties count half (Mann-Whitney U)."""
    neg = np.sort(neg)
    below = np.searchsorted(neg, pos, "left")  # neg scores strictly below each pos score
    ties = np.searchsorted(neg, pos, "right") - below
    return float((below.sum() + 0.5 * ties.sum()) / (len(pos) * len(neg)))


def summarize(p, y, ref):
    return {
        "accuracy": float((p.argmax(1) == y).mean()),
        "confidence": float(p.max(1).mean()),
        "entropy": float(entropy(p).mean()),
        "agreement": float((p.argmax(1) == ref.argmax(1)).mean()),
        "kl": float((ref * (np.log(ref + 1e-12) - np.log(p + 1e-12))).sum(1).mean()),
        "auroc_entropy": auroc(entropy(p), entropy(ref)),
    }


def faulty_sets(name, severity, X_tr, X_te, seed):
    """Corrupted training and public clouds. Point corruptions are drawn per seed; the ray-cast
    ones are one precomputed draw (Run A), the same for every seed."""
    if name in ("occlusion", "lidar"):
        d = np.load(RAYCAST)
        return d[f"{name}_train"][severity - 1], d[f"{name}_test"][severity - 1]
    i = CORRUPTIONS.index(name)
    tr = corruptions.corrupt(X_tr, name, severity, np.random.default_rng([seed, i, severity, 0]))
    te = corruptions.corrupt(X_te, name, severity, np.random.default_rng([seed, i, severity, 1]))
    return tr, te


def train(X, y, n_classes, dev, seed, epochs):
    torch.manual_seed(seed)  # same initial weights for the clean and the faulty robot of a seed
    return fit(PointNet(n_classes), X, y, dev, epochs=epochs, batch_size=BATCH, seed=seed)


def main(seed=0, epochs=EPOCHS, names=CORRUPTIONS, severities=SEVERITIES):
    OUT.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, X_te, y_te, classes = modelnet.load()
    X_tr, X_te = X_tr[:, :N_POINTS], X_te[:, :N_POINTS]
    dev, k = device(), len(classes)

    clean_pt = OUT / f"clean_seed{seed}.pt"
    clean = PointNet(k).to(dev)
    if clean_pt.exists():
        clean.load_state_dict(torch.load(clean_pt, map_location=dev))
    else:
        clean = train(X_tr, y_tr, k, dev, seed, epochs)
        torch.save(clean.state_dict(), clean_pt)
    ref = predict_proba(clean, X_te, dev, batch_size=64)
    np.savez(OUT / f"clean_seed{seed}.npz", proba=ref, y=y_te)
    print(f"seed {seed}: clean robot accuracy {(ref.argmax(1) == y_te).mean():.3f}")

    for name in names:
        for sev in severities:
            out = OUT / f"{name}_s{sev}_seed{seed}.json"
            if out.exists():
                continue
            t0 = time.time()
            Xf_tr, Xf_te = faulty_sets(name, sev, X_tr, X_te, seed)
            faulty = train(Xf_tr, y_tr, k, dev, seed, epochs)
            rows = {
                "clean_model_clean_P": ref,
                "clean_model_faulty_P": predict_proba(clean, Xf_te, dev, batch_size=64),
                "faulty_model_clean_P": predict_proba(faulty, X_te, dev, batch_size=64),
                "faulty_model_faulty_P": predict_proba(faulty, Xf_te, dev, batch_size=64),
            }
            results = {row: summarize(p, y_te, ref) for row, p in rows.items()}
            np.savez_compressed(out.with_suffix(".npz"), **{r: p.astype(np.float16) for r, p in rows.items()})
            out.write_text(json.dumps({"corruption": name, "severity": sev, "seed": seed, "epochs": epochs,
                                       "points_train": Xf_tr.shape[1], "points_public": Xf_te.shape[1], "rows": results}, indent=2))
            r = results["faulty_model_faulty_P"]
            print(f"{name} s{sev} seed {seed}: long-standing fault agreement {r['agreement']:.3f}, "
                  f"auroc {r['auroc_entropy']:.2f} ({time.time() - t0:.0f}s)")


def floor(seeds=(0, 1, 2)):
    """Two healthy robots with different seeds: the agreement / KL / AUROC a fault must beat."""
    p = {s: np.load(OUT / f"clean_seed{s}.npz") for s in seeds}
    pairs = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1 :]]
    stats = [summarize(p[b]["proba"], p[b]["y"], p[a]["proba"]) for a, b in pairs]
    return {m: (float(np.mean([s[m] for s in stats])), float(np.std([s[m] for s in stats]))) for m in stats[0]}


def table(seeds=(0, 1, 2)):
    """Mean +- std over seeds for every corruption, severity, row and metric."""
    runs = [json.loads(f.read_text()) for f in sorted(OUT.glob("*_s?_seed?.json"))]
    out = {}
    for r in runs:
        for row, m in r["rows"].items():
            for metric, v in m.items():
                out.setdefault((r["corruption"], r["severity"], row, metric), []).append(v)
    return {key: (float(np.mean(v)), float(np.std(v)), len(v)) for key, v in out.items()}


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:3]]
    main(*args)
