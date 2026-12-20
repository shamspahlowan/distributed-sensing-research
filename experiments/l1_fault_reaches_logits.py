"""Lead L1: does a robot's sensor fault reach the logits it shares?

Predict first (write it in NOTES.md), for the tilt fault:
  - Which row has the lowest accuracy?
  - In that row, does confidence fall as much as accuracy? If not, the robot is confidently
    wrong, and uncertainty weighting would trust it.

Every row is scored on the public set P (the ModelNet40 test split; its labels are used only
for scoring, never for training):
  clean model,  clean P   reference robot
  clean model,  faulty P  sensor broke after training
  faulty model, clean P   fault only in the training data; P not seen through the sensor
  faulty model, faulty P  fault in training data and in what the robot shares

Run:  uv run python -m experiments.l1_fault_reaches_logits tilt [seed] [epochs]
Writes results/l1_<fault>_s<seed>.json. The seed sets weight init, batch order and the fault's randomness.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lab import faults, modelnet
from lab.models import PointNet, device
from lab.train import fit, predict_proba

OUT = Path("results")
N_POINTS = 1024  # sensor profile: the first N of the 2048 cached points (they are in random order)
EPOCHS = 20
BATCH = 32  # PointNet's 1024 features per point make large batches heavy on a laptop GPU


def summarize(proba, y, reference):
    """Accuracy needs labels; the other three use only what the robot would share."""
    entropy = -(proba * np.log(proba + 1e-12)).sum(1)
    return {
        "accuracy": float((proba.argmax(1) == y).mean()),
        "confidence": float(proba.max(1).mean()),
        "entropy": float(entropy.mean()),
        "agreement_with_clean": float((proba.argmax(1) == reference.argmax(1)).mean()),
    }


def main(fault_name="tilt", seed=0, epochs=EPOCHS, n_points=N_POINTS):
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fault = getattr(faults, fault_name)

    X_tr, y_tr, X_te, y_te, names = modelnet.load()
    X_tr, X_te = X_tr[:, :n_points], X_te[:, :n_points]
    Xf_tr, Xf_te = fault(X_tr, rng), fault(X_te, rng)
    assert Xf_tr.shape == X_tr.shape and Xf_te.shape == X_te.shape, "faults must keep the shape"
    print(f"{len(X_tr)} train / {len(X_te)} public clouds, {n_points} points, fault: {fault_name}, seed {seed}")

    dev = device()
    t0 = time.time()
    clean = fit(PointNet(len(names)), X_tr, y_tr, dev, epochs=epochs, batch_size=BATCH, seed=seed)
    faulty = fit(PointNet(len(names)), Xf_tr, y_tr, dev, epochs=epochs, batch_size=BATCH, seed=seed)
    print(f"trained both robots in {time.time() - t0:.0f}s")

    ref = predict_proba(clean, X_te, dev, batch_size=64)
    rows = {
        "clean model,  clean P": ref,
        "clean model,  faulty P": predict_proba(clean, Xf_te, dev, batch_size=64),
        "faulty model, clean P": predict_proba(faulty, X_te, dev, batch_size=64),
        "faulty model, faulty P": predict_proba(faulty, Xf_te, dev, batch_size=64),
    }
    results = {name: summarize(p, y_te, ref) for name, p in rows.items()}

    print(f"\n{'':24}{'accuracy':>10}{'confidence':>12}{'entropy':>9}{'agree':>8}")
    for name, r in results.items():
        print(f"{name:24}{r['accuracy']:10.3f}{r['confidence']:12.3f}{r['entropy']:9.3f}{r['agreement_with_clean']:8.3f}")

    out = OUT / f"l1_{fault_name}_s{seed}.json"
    out.write_text(json.dumps({"fault": fault_name, "seed": seed, "n_points": n_points, "epochs": epochs, "rows": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "tilt", *(int(a) for a in args[1:3]))
