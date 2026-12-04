"""Triangle-count reduction (mesh decimation) by quadric-error edge collapse.

No GUI or model dependency, numpy only.  Pipeline (``simplify_triangles``):
  1. weld          STL is a triangle soup; identical corners are merged into shared vertices and
                   degenerate / duplicate triangles are dropped.
  2. pre-cluster   only for huge meshes (over 250 000 triangles): a fast grid clustering brings the
                   count down first.  It can leave small holes and non-manifold spots, which the
                   collapse loop then must not touch, so the final count may stay above the target
                   (the importers report that).  Below the limit the collapse loop runs on the full
                   mesh: about 5 s for 80 000 triangles.
  3. collapse      Garland-Heckbert: every vertex carries a quadric (sum of squared distances to the
                   planes of its triangles).  The cheapest edge is collapsed first, to the point that
                   keeps that error smallest, until the target count is reached or the cheapest
                   remaining collapse would cost more than ``max_error``.

A collapse is refused when it would
  * flip or crush a neighbouring triangle (normal turns by more than ~78 degrees),
  * break the surface topology (link condition: the edge's two end points may only share the
    triangles' opposite corners as neighbours),
  * pinch an open boundary (an interior edge between two boundary vertices), or
  * touch a vertex on a non-manifold edge.
Boundary vertices of open meshes never move (a boundary edge collapses onto one of its end
points), so holes and outlines keep their shape.

Limits (be aware):
  * The target is a goal, not a guarantee.  The result can have more triangles when no safe collapse
    is left (a closed mesh never goes below 4 triangles).
  * Error is the area-weighted RMS distance of a vertex to the ORIGINAL triangle planes it stands
    for, accumulated along the way.  ``max_error`` is that distance as a fraction of the longest
    side of the mesh's bounding box; single vertices can deviate somewhat more than the RMS.
  * Thin features can vanish or thicken; there is no feature-preservation beyond the error metric.
"""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from validation import ValidationError

_FLIP_COS = 0.2  # new normal must stay within ~78 degrees of the old one
_MIN_AREA2 = 1e-12  # (2 x area) below which a collapse result counts as crushed; mesh is normalised to size 1
_PRE_LIMIT = 250000  # above this many triangles the (lossy, topology-damaging) grid pre-clustering is used


# ------------------------------------------------------------------ welding
def weld_vertices(tris: np.ndarray, tol: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Triangle soup (T,3,3) -> (vertices (V,3), faces (F,3)); degenerate and duplicate faces removed."""
    pts = np.asarray(tris, dtype=float).reshape(-1, 3)
    if tol is None:
        extent = float((pts.max(axis=0) - pts.min(axis=0)).max())
        tol = max(extent * 1e-7, 1e-12)
    keys = np.round(pts / tol).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    count = int(inverse.max()) + 1
    verts = np.zeros((count, 3))
    np.add.at(verts, inverse, pts)
    verts /= np.bincount(inverse, minlength=count)[:, None]
    return _clean_faces(verts, inverse.reshape(-1, 3))


def _clean_faces(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    keep = (a != b) & (b != c) & (a != c)
    faces = faces[keep]
    if len(faces):  # zero-area triangles (collinear corners) carry no surface
        twice_area = np.linalg.norm(
            np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]), axis=1
        )
        faces = faces[twice_area > 1e-14]
    if len(faces):
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(first)]
    return verts, faces


def _compact(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return verts[used], np.asarray(inverse).reshape(-1, 3)


def _cluster(verts: np.ndarray, faces: np.ndarray, cell: float) -> Tuple[np.ndarray, np.ndarray]:
    keys = np.floor(verts / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    count = int(inverse.max()) + 1
    out = np.zeros((count, 3))
    np.add.at(out, inverse, verts)
    out /= np.bincount(inverse, minlength=count)[:, None]
    return _clean_faces(out, inverse[faces])


def precluster(verts: np.ndarray, faces: np.ndarray, want: int) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-cluster (mesh of size ~1) with the largest cell that still leaves at least ``want`` faces."""
    lo_cell, hi_cell = 1e-6, 1.0
    for _ in range(14):
        mid = math.sqrt(lo_cell * hi_cell)
        if len(_cluster(verts, faces, mid)[1]) >= want:
            lo_cell = mid
        else:
            hi_cell = mid
    v, f = _cluster(verts, faces, lo_cell)
    return _compact(v, f)


# ------------------------------------------------------------------ quadrics
def _plane_quadric(normal: np.ndarray, point: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """weight * p p^T for the plane (unit normal, point), vectorised over the first axis."""
    p = np.concatenate([normal, -(normal * point).sum(axis=1, keepdims=True)], axis=1)
    return weight[:, None, None] * p[:, :, None] * p[:, None, :]


def _edge_table(faces: np.ndarray):
    """Unique undirected edges with their face count and one incident face."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(len(faces)), 3)
    e.sort(axis=1)
    uniq, first, counts = np.unique(e, axis=0, return_index=True, return_counts=True)
    return uniq, owner[first], counts


def _build_quadrics(verts, faces, boundary_weight):
    nv = len(verts)
    q = np.zeros((nv, 4, 4))
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(n, axis=1)
    ok = area2 > 1e-300
    unit = np.zeros_like(n)
    unit[ok] = n[ok] / area2[ok, None]
    kq = _plane_quadric(unit, p0, area2 / 2.0)
    area = np.zeros(nv)  # per vertex: total area of the triangles its quadric was built from
    for k in range(3):
        np.add.at(q, faces[:, k], kq)
        np.add.at(area, faces[:, k], area2 / 2.0)

    edges, owner, counts = _edge_table(faces)
    boundary = np.zeros(nv, dtype=bool)
    locked = np.zeros(nv, dtype=bool)
    border = counts == 1
    boundary[edges[border].reshape(-1)] = True
    locked[edges[counts > 2].reshape(-1)] = True
    # Penalty planes through every boundary edge, perpendicular to its face: keep outlines in place.
    be, bf = edges[border], owner[border]
    if len(be):
        d = verts[be[:, 1]] - verts[be[:, 0]]
        length = np.linalg.norm(d, axis=1)
        side = np.cross(d, unit[bf])
        norm = np.linalg.norm(side, axis=1)
        good = norm > 1e-300
        side[good] /= norm[good, None]
        kb = _plane_quadric(side[good], verts[be[good, 0]], boundary_weight * length[good] ** 2)
        for k in range(2):
            np.add.at(q, be[good, k], kb)
    return q, area, boundary, locked, edges


# ------------------------------------------------------------------ collapse loop
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _normal(a, b, c):
    return _cross(_sub(b, a), _sub(c, a))


def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


# A symmetric 4x4 quadric is kept as its 10 upper-triangle numbers [a b c d, e f g, h i, j] plus an
# 11th number, the triangle area it was built from (cost / area = mean squared distance).  Plain
# float arithmetic is several times faster than numpy for matrices this small.
_TRI_I = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
_TRI_J = [0, 1, 2, 3, 1, 2, 3, 2, 3, 3]


def _quadric_error(q, p):
    a, b, c, d, e, f, g, h, i, j, _area = q
    x, y, z = p
    return a * x * x + e * y * y + h * z * z + 2.0 * (b * x * y + c * x * z + f * y * z + d * x + g * y + i * z) + j


def _quadric_optimum(q):
    """Point minimising the quadric error, or None when the 3x3 system is (nearly) singular."""
    a, b, c, d, e, f, g, h, i, _, _area = q
    scale = (a + e + h) / 3.0
    if scale <= 0.0:
        return None
    c00, c01, c02 = e * h - f * f, c * f - b * h, b * f - c * e
    det = a * c00 + b * c01 + c * c02
    if abs(det) <= 1e-10 * scale ** 3:
        return None
    c11, c12, c22 = a * h - c * c, b * c - a * f, a * e - b * b
    rx, ry, rz = -d, -g, -i
    return [
        (c00 * rx + c01 * ry + c02 * rz) / det,
        (c01 * rx + c11 * ry + c12 * rz) / det,
        (c02 * rx + c12 * ry + c22 * rz) / det,
    ]


def decimate(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    max_error: Optional[float] = None,
    boundary_weight: float = 100.0,
    progress: Optional[Callable[[float], None]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quadric edge collapse on a welded mesh of size ~1.  ``max_error`` is a distance in mesh units."""
    nv = len(verts)
    q_full, area_arr, bnd_arr, lock_arr, edges = _build_quadrics(verts, faces, boundary_weight)
    q = np.column_stack([q_full[:, _TRI_I, _TRI_J], area_arr]).tolist()  # per vertex: 10 numbers + area
    del q_full
    pos = [list(map(float, v)) for v in verts]
    tri = [list(map(int, f)) for f in faces]
    alive_face = [True] * len(tri)
    alive_vert = [True] * nv
    version = [0] * nv
    bnd = bnd_arr.tolist()
    locked = lock_arr.tolist()
    vfaces = [set() for _ in range(nv)]
    for fi, f in enumerate(tri):
        for v in f:
            vfaces[v].add(fi)
    nfaces = len(tri)
    floor_faces = 1 if any(bnd) else 4
    err_sq = None if max_error is None else max_error * max_error
    start_faces = nfaces

    def neighbours(x):
        out = set()
        for f in vfaces[x]:
            out.update(tri[f])
        out.discard(x)
        return out

    def best_position(u, v):
        qs = [x + y for x, y in zip(q[u], q[v])]
        pu, pv = pos[u], pos[v]
        if bnd[u] and bnd[v]:
            cands = [pu, pv]  # a boundary edge collapses onto an end point: the outline never moves
        elif bnd[u]:
            cands = [pu]
        elif bnd[v]:
            cands = [pv]
        else:
            cands = [pu, pv, [(pu[i] + pv[i]) / 2.0 for i in range(3)]]
            best_point = _quadric_optimum(qs)
            if best_point is not None:
                cands.append(best_point)
        best, best_cost = None, math.inf
        for c in cands:
            cost = _quadric_error(qs, c)
            if cost < best_cost:
                best, best_cost = c, cost
        return max(best_cost, 0.0), best

    counter = itertools.count()
    heap: list = []

    def push(u, v):
        cost, where = best_position(u, v)
        heapq.heappush(heap, (cost, next(counter), u, v, version[u], version[v], where))

    for u, v in edges.tolist():
        if not (locked[u] or locked[v]):
            push(u, v)

    def flips(u, v, where, shared):
        for f in (vfaces[u] | vfaces[v]) - shared:
            a, b, c = tri[f]
            old = (pos[a], pos[b], pos[c])
            new = tuple(where if x in (u, v) else pos[x] for x in (a, b, c))
            n0, n1 = _normal(*old), _normal(*new)
            l0, l1 = _norm(n0), _norm(n1)
            if l0 < 1e-15:
                continue  # already degenerate: nothing to protect
            if l1 < _MIN_AREA2:
                return True
            if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] < _FLIP_COS * l0 * l1:
                return True
        return False

    done = 0
    while heap and nfaces > target_faces:
        cost, _, u, v, vu, vv, where = heapq.heappop(heap)
        if not (alive_vert[u] and alive_vert[v]) or version[u] != vu or version[v] != vv:
            continue  # stale entry
        if err_sq is not None and cost > err_sq * max(q[u][10] + q[v][10], 1e-30):
            continue  # mean squared distance (cost / area) over the limit; re-pushed if a neighbour changes
        shared = vfaces[u] & vfaces[v]
        if len(shared) not in (1, 2) or nfaces - len(shared) < floor_faces:
            continue
        if bnd[u] and bnd[v] and len(shared) == 2:
            continue  # interior edge joining two boundary vertices: would pinch the outline
        if neighbours(u) & neighbours(v) != {x for f in shared for x in tri[f]} - {u, v}:
            continue  # link condition
        if flips(u, v, where, shared):
            continue

        # ---- collapse v into u
        pos[u] = [float(x) for x in where]
        q[u] = [x + y for x, y in zip(q[u], q[v])]
        bnd[u] = bnd[u] or bnd[v]
        for f in shared:
            alive_face[f] = False
            for x in tri[f]:
                vfaces[x].discard(f)
        for f in list(vfaces[v]):
            tri[f] = [u if x == v else x for x in tri[f]]
            vfaces[u].add(f)
        vfaces[v] = set()
        alive_vert[v] = False
        version[u] += 1
        nfaces -= len(shared)
        for w in neighbours(u):
            if not locked[w]:
                push(u, w)
        done += 1
        if progress and done % 64 == 0:
            progress(min(1.0, (start_faces - nfaces) / max(1, start_faces - target_faces)))

    keep = [i for i, ok in enumerate(alive_face) if ok]
    new_faces = np.array([tri[i] for i in keep], dtype=int).reshape(-1, 3)
    return _compact(np.array(pos), new_faces)


# ------------------------------------------------------------------ public entry point
def sub_progress(progress: Optional[Callable[[float], None]], lo: float, hi: float):
    """A progress callback that reports its 0..1 range as lo..hi of an outer callback."""
    if progress is None:
        return None
    return lambda f: progress(lo + (hi - lo) * max(0.0, min(1.0, f)))


def parse_reduction_inputs(target_text, error_percent_text) -> Tuple[Optional[int], Optional[float]]:
    """Dialog entries -> (reduce_to or None, max_error fraction or None).  0 means 'off'."""
    from validation import parse_float

    n = parse_float(target_text, "reduce to")
    pct = parse_float(error_percent_text, "max error")
    if n < 0 or n != int(n):
        raise ValidationError("reduce to: must be a whole number, 0 or more")
    if pct < 0:
        raise ValidationError("max error: must not be negative")
    return (int(n) or None), (pct / 100.0 or None)


def reduce_triangles(
    tris: np.ndarray,
    reduce_to: Optional[int] = None,
    max_error: Optional[float] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """Used by the importers.  ``None`` or 0 turns a limit off; with both off nothing is changed.

    Returns (triangles, note) where note describes what happened, or None when nothing changed.
    """
    reduce_to = int(reduce_to) if reduce_to else None
    max_error = max_error if max_error else None
    if reduce_to is None and max_error is None:
        return tris, None
    out = simplify_triangles(tris, reduce_to, max_error, progress)
    if len(out) == len(tris):
        if reduce_to is not None and len(tris) <= reduce_to:
            return tris, None  # already at or below the target: nothing was asked for
        return tris, "no triangles could be removed within the limits (try a larger max error)"
    note = f"reduced {len(tris)} -> {len(out)} triangles"
    if reduce_to is not None and len(out) > reduce_to:
        note += f" (target {reduce_to} not reachable without breaking the surface or exceeding the error limit)"
    return out, note


def simplify_triangles(
    tris: np.ndarray,
    target_faces: Optional[int] = None,
    max_error: Optional[float] = None,
    progress: Optional[Callable[[float], None]] = None,
    pre_limit: int = _PRE_LIMIT,
) -> np.ndarray:
    """Reduce a triangle soup (T,3,3) to about ``target_faces`` triangles, returned as (T',3,3).

    ``max_error``: largest allowed deviation as a FRACTION of the bounding box's longest side
    (0.01 = 1 %).  With only ``max_error`` the mesh is reduced as far as that allows; with only
    ``target_faces`` the error is unlimited; with both, whichever limit is hit first stops it.
    Returns the input unchanged when it already has no more triangles than the target.
    """  # noqa: D205
    tris = np.asarray(tris, dtype=float)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValidationError("expected a non-empty list of triangles")
    if target_faces is None and max_error is None:
        raise ValidationError("give a target triangle count, a maximum error, or both")
    if target_faces is not None and (int(target_faces) != target_faces or target_faces < 1):
        raise ValidationError("target triangle count must be a whole number of at least 1")
    if max_error is not None and not (math.isfinite(max_error) and max_error > 0):
        raise ValidationError("maximum error must be a positive number")
    if target_faces is not None and len(tris) <= target_faces:
        return tris  # the target counts as hit already, whatever the error limit is

    flat = tris.reshape(-1, 3)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    size = float((hi - lo).max())
    if size <= 0:
        raise ValidationError("the mesh has no size")
    norm_tris = (tris - lo) / size  # bounding box now has longest side 1: conditioning and tolerances
    verts, faces = weld_vertices(norm_tris)
    if len(faces) == 0:
        raise ValidationError("every triangle is degenerate")
    target = 0 if target_faces is None else int(target_faces)
    if len(faces) > pre_limit:
        verts, faces = precluster(verts, faces, max(pre_limit, int(target * 1.5)))
    verts, faces = decimate(verts, faces, target, max_error, progress=progress)
    out = verts[faces] * size + lo
    return out
