"""Real cuboid and wedge meshes.

Meshes are built centred on the shape's BOUNDING-BOX CENTRE so that rotating about
the origin of the local mesh rotates about the bounding-box centre.

Wedge: a right triangular prism.  The triangle lies in the plane perpendicular to
the extrusion axis and fills the whole bounding box:  one vertical face on the
``high_side`` (default +Z), a flat bottom, and a slope descending toward the
opposite side.  The wedge's centroid is NOT at the bounding-box centre.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import CUBOID, CYLINDER, WEDGE


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # (N, 3)
    faces: tuple  # tuple of tuples of vertex indices, outward-wound

    def transformed(self, matrix, translation) -> "Mesh":
        v = self.vertices @ np.asarray(matrix, dtype=float).T + np.asarray(translation, dtype=float)
        return Mesh(v, self.faces)

    def bounds(self):
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def volume(self) -> float:
        total = 0.0
        for face in self.faces:
            a = self.vertices[face[0]]
            for i in range(1, len(face) - 1):
                b, c = self.vertices[face[i]], self.vertices[face[i + 1]]
                total += float(np.dot(a, np.cross(b, c))) / 6.0
        return total

    def polygons(self) -> list:
        return [self.vertices[list(face)] for face in self.faces]

    def triangle_face_count(self) -> int:
        return sum(1 for f in self.faces if len(f) == 3)

    def quad_face_count(self) -> int:
        return sum(1 for f in self.faces if len(f) == 4)


def _orient_outward(vertices: np.ndarray, faces) -> tuple:
    """Re-wind faces of a convex solid so every normal points away from its centre."""
    centre = vertices.mean(axis=0)
    out = []
    for face in faces:
        pts = vertices[list(face)]
        normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if np.dot(normal, pts.mean(axis=0) - centre) < 0:
            face = tuple(reversed(face))
        out.append(tuple(face))
    return tuple(out)


def cuboid_mesh(size) -> Mesh:
    sx, sy, sz = (float(s) for s in size)
    verts = np.array(
        [
            [(i & 1) - 0.5, ((i >> 1) & 1) - 0.5, ((i >> 2) & 1) - 0.5]
            for i in range(8)
        ]
    ) * np.array([sx, sy, sz])
    faces = [
        (0, 1, 3, 2),  # -z
        (4, 5, 7, 6),  # +z
        (0, 1, 5, 4),  # -y
        (2, 3, 7, 6),  # +y
        (0, 2, 6, 4),  # -x
        (1, 3, 7, 5),  # +x
    ]
    return Mesh(verts, _orient_outward(verts, faces))


_HIGH_SIDE_QUARTER_TURNS = {"+z": 0, "+x": 1, "-z": 2, "-x": 3}


def wedge_mesh(size, high_side: str = "+z") -> Mesh:
    if high_side not in _HIGH_SIDE_QUARTER_TURNS:
        raise ValueError(f"unknown wedge high side: {high_side}")
    sx, sy, sz = (float(s) for s in size)
    # Normalised (unit) prism, vertical face on +z, slope descending toward -z.
    unit = np.array(
        [
            [-0.5, -0.5, -0.5],  # 0  triangle at x = -0.5
            [-0.5, -0.5, 0.5],  # 1
            [-0.5, 0.5, 0.5],  # 2
            [0.5, -0.5, -0.5],  # 3  triangle at x = +0.5
            [0.5, -0.5, 0.5],  # 4
            [0.5, 0.5, 0.5],  # 5
        ]
    )
    turns = _HIGH_SIDE_QUARTER_TURNS[high_side]
    theta = np.deg2rad(90.0 * turns)
    c, s = round(float(np.cos(theta))), round(float(np.sin(theta)))
    ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)  # maps +z -> +x for 1 turn
    unit = unit @ ry.T
    verts = unit * np.array([sx, sy, sz])
    faces = [
        (0, 1, 2),  # triangle
        (3, 4, 5),  # triangle
        (0, 1, 4, 3),  # bottom
        (1, 2, 5, 4),  # vertical face
        (0, 2, 5, 3),  # slope
    ]
    return Mesh(verts, _orient_outward(verts, faces))


def cylinder_mesh(size, axis: str = "x", segments: int = 32) -> Mesh:
    """Cylinder inscribed in the bounding box ``size``; its round faces point along ``axis``."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f"unknown cylinder axis: {axis}")
    ai = "xyz".index(axis)
    o1, o2 = [i for i in range(3) if i != ai]  # (o1, o2, ai) is a cyclic permutation -> right-handed
    size = [float(s) for s in size]
    ang = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    verts = np.zeros((2 * segments, 3))
    for end, h in enumerate((-0.5, 0.5)):
        sl = slice(end * segments, (end + 1) * segments)
        verts[sl, ai] = h * size[ai]
        verts[sl, o1] = 0.5 * size[o1] * np.cos(ang)
        verts[sl, o2] = 0.5 * size[o2] * np.sin(ang)
    faces = [tuple(range(segments)), tuple(range(segments, 2 * segments))]
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, segments + j, segments + i))
    return Mesh(verts, _orient_outward(verts, faces))


def local_mesh(kind: str, size, high_side: str = "+z", cyl_axis: str = "x") -> Mesh:
    if kind == CUBOID:
        return cuboid_mesh(size)
    if kind == WEDGE:
        return wedge_mesh(size, high_side)
    if kind == CYLINDER:
        return cylinder_mesh(size, cyl_axis)
    raise ValueError(f"unknown shape kind: {kind}")


def world_mesh(kind: str, size, position, matrix, high_side: str = "+z", cyl_axis: str = "x") -> Mesh:
    """Mesh in world space: rotated about the bounding-box centre, then moved to ``position``."""
    return local_mesh(kind, size, high_side, cyl_axis).transformed(matrix, position)


def unrotated_bounds(position, size):
    """Bounding-box extents of an unrotated shape centred at ``position``."""
    p = np.asarray(position, dtype=float)
    h = np.asarray(size, dtype=float) / 2.0
    return p - h, p + h
