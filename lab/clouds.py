"""Mesh -> point cloud. lab/modelnet.py calls these three functions to build the dataset cache."""

import numpy as np


def load_off(path):
    """Read a ModelNet .off file. Returns (vertices, faces): float (V, 3) and int (F, 3).

    About 2,900 files have a broken first line such as "OFF481 400 0" (counts glued to "OFF").
    """
    with open(path) as f:
        tokens = f.read().split()
    if tokens[0] == "OFF":
        tokens = tokens[1:]
    elif tokens[0].startswith("OFF"):
        tokens[0] = tokens[0][3:]  # the broken header: split "OFF481" into "OFF", "481"
    else:
        raise ValueError(f"not an OFF file (starts with {tokens[0][:20]!r})")
    n_vertices, n_faces = int(tokens[0]), int(tokens[1])
    body = tokens[3:]  # tokens[2] is the edge count, always 0 and unused
    vertices = np.array(body[: 3 * n_vertices], dtype=np.float64).reshape(n_vertices, 3)
    faces = np.array(body[3 * n_vertices : 3 * n_vertices + 4 * n_faces], dtype=np.int64).reshape(n_faces, 4)
    if not (faces[:, 0] == 3).all():  # each face line is "3 a b c"; anything else is not a triangle
        raise ValueError("mesh has non-triangle faces")
    return vertices, faces[:, 1:]


def sample_points(vertices, faces, n, rng):
    """n points spread uniformly over the mesh surface, in random order. Returns (n, 3)."""
    triangles = vertices[faces]  # (F, 3 corners, 3 coords)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() == 0:
        raise ValueError("mesh has zero surface area")
    pick = rng.choice(len(faces), size=n, p=area / area.sum())
    u, v = rng.random((2, n, 1))
    outside = u + v > 1  # (u, v) fell in the other half of the parallelogram: fold it back
    u, v = np.where(outside, 1 - u, u), np.where(outside, 1 - v, v)
    return a[pick] + u * (b[pick] - a[pick]) + v * (c[pick] - a[pick])


def normalize(points):
    """Center on the centroid and scale so the farthest point is at distance 1."""
    centered = points - points.mean(axis=0)
    return centered / np.linalg.norm(centered, axis=1).max()
