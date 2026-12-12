"""Mesh -> point cloud. YOUR CODE: this is the mesh-sampling exercise.

lab/modelnet.py calls these three functions to build the dataset cache, so keep the
signatures. Replace each `raise` with your implementation.
"""

import numpy as np


def load_off(path):
    """Read a ModelNet .off file.

    Returns (vertices, faces): float array (V, 3) and int array (F, 3).
    About 2,900 files have a broken first line such as "OFF481 400 0" (counts glued to
    "OFF"); data/bad_headers.txt lists them. Your parser must handle both forms.
    """
    raise NotImplementedError("your exercise: parse the .off file")


def sample_points(vertices, faces, n, rng):
    """n points spread uniformly over the mesh surface, in random order.

    Pick triangles with probability proportional to their area, then a random point inside
    each picked triangle. Returns a float array (n, 3). Use rng (a numpy Generator) for all
    randomness so the dataset is reproducible.
    """
    raise NotImplementedError("your exercise: area-weighted surface sampling")


def normalize(points):
    """Center on the centroid and scale so the farthest point is at distance 1."""
    raise NotImplementedError("your exercise: unit-sphere normalization")
