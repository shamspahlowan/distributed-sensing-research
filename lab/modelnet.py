"""ModelNet40 as arrays: sample every mesh once with your lab/clouds.py, cache the result.

The cache is data/modelnet40_<n>.npz (about 300 MB for 2048 points, git-ignored). Delete it
whenever you change clouds.py so it is rebuilt.
"""

from pathlib import Path

import numpy as np

from lab import clouds

ROOT = Path("data/ModelNet40")


def class_names(root=ROOT):
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def meshes(split, root=ROOT):
    """(label, path) for every mesh of a split, in the order the cache stores them."""
    for label, name in enumerate(class_names(root)):
        for path in sorted((root / name / split).glob("*.off")):
            yield label, path


def build_cache(n_points=2048, root=ROOT, seed=0):
    rng = np.random.default_rng(seed)
    names = class_names(root)
    arrays = {}
    for split in ("train", "test"):
        X, y = [], []
        for label, path in meshes(split, root):
            try:
                vertices, faces = clouds.load_off(path)
                points = clouds.normalize(clouds.sample_points(vertices, faces, n_points, rng))
            except Exception as e:
                raise RuntimeError(f"{path}: {e}") from e
            X.append(np.asarray(points, np.float32))
            y.append(label)
        arrays[f"X_{split}"], arrays[f"y_{split}"] = np.stack(X), np.array(y, np.int64)
        print(f"{split}: {len(y)} shapes")
    out = Path(f"data/modelnet40_{n_points}.npz")
    np.savez(out, classes=np.array(names), **arrays)
    return out


def load(n_points=2048):
    """X_train, y_train, X_test, y_test, class names. Builds the cache on first use."""
    path = Path(f"data/modelnet40_{n_points}.npz")
    if not path.exists():
        build_cache(n_points)
    d = np.load(path)
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"], list(d["classes"])
