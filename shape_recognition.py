"""Recognise boxes, cylinders and rectangles in a triangle mesh.

Why: every mesh triangle costs two wedges (8 console commands).  A box is 12 triangles but ONE cuboid,
a 32-sided cylinder is 124 triangles but ONE cylinder, and any flat rectangle is 2 triangles but ONE slab.

Method (all tolerances are relative, see the constants below)
  1. Weld vertices, drop degenerate / duplicate triangles, make the winding outward (signed volume).
  2. Flood-fill coplanar triangles into planar REGIONS and trace each region's boundary loop(s).
  3. A region with one loop of four ~90 degree corners and equal opposite sides is a RECTANGLE.
  4. BOX: six rectangles that share their sides pairwise and close up with eight corners.
  5. CYLINDER: a regular polygon cap whose edges all border rectangles that run parallel to one axis
     and end on a second cap on the same circle - a closed, outward-facing prism with >= min facets.
  6. Rectangles that belong to neither become thin cuboid slabs; everything else stays triangles.

Only COMPLETE clean solids are converted.  A cylinder fused to a plate, a tube, a hole, or a box with
a notch is not a box/cylinder, so its faces fall through to slabs / triangles.  Nothing is guessed.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from config import CUBOID, CYLINDER
from parts import PartSpec
from validation import ValidationError

COS_TOL = 2e-6  # planar region: 1 - cos(angle to the seed normal) below this (~0.1 degree)
PLANE_TOL = 2e-4  # ... and every vertex within this fraction of the bbox diagonal of the plane
RIGHT_TOL = 2e-3  # |cos| of a "right angle"
SIDE_TOL = 2e-3  # relative difference of opposite sides
LINE_TOL = 1e-4  # sin of the angle below which a boundary vertex counts as collinear
CIRCLE_TOL = 2e-3  # circle-fit residual as a fraction of the radius


@dataclass
class Recognition:
    parts: List[PartSpec]
    leftover: np.ndarray  # (m, 3, 3) triangles that stay triangles
    boxes: int = 0
    cylinders: int = 0
    slabs: int = 0
    triangles_in: int = 0
    polygons: int = 0  # flat faces redrawn with fewer triangles
    saved: int = 0  # triangles removed that way
    notes: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- orientation helpers
def _signed_perms():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for col, (row, sg) in enumerate(zip(perm, signs)):
                m[row, col] = sg
            if round(np.linalg.det(m)) == 1:
                mats.append((m, perm))
    return mats


_ROTATIONS = _signed_perms()  # the 24 rotations that map the coordinate axes onto themselves


def _identity_or(m: np.ndarray) -> Optional[np.ndarray]:
    return None if np.allclose(m, np.eye(3), atol=1e-9) else m


def aligned_frame(axes: np.ndarray, extents) -> Tuple[Optional[np.ndarray], tuple]:
    """Box frame closest to the world axes.

    ``axes``: columns = three orthonormal edge directions; ``extents``: box length along each column.
    Returns (orientation or None when axis-aligned, size).  A box looks the same after any of the 24
    axis-permuting rotations, so the one with the smallest rotation is chosen.
    """
    axes = np.array(axes, dtype=float)
    u_, _, vt_ = np.linalg.svd(axes)  # real meshes are a hair off square: snap to the nearest exact rotation
    axes = u_ @ vt_
    if np.linalg.det(axes) < 0:
        axes[:, 2] = -axes[:, 2]
    best = None
    for p, perm in _ROTATIONS:
        m = axes @ p
        key = float(np.trace(m))
        if best is None or key > best[0] + 1e-9:
            best = (key, m, perm)
    _, m, _ = best
    # sizes follow the columns: column c of ``m`` is +/- axes[:, perm index]
    sizes = []
    for c in range(3):
        j = int(np.argmax(np.abs(axes.T @ m[:, c])))
        sizes.append(float(extents[j]))
    # snap tiny numerical noise on an axis-aligned box to the exact identity
    if np.allclose(m, np.eye(3), atol=1e-6):
        m = np.eye(3)
    return _identity_or(m), tuple(sizes)


def cylinder_frame(axis_dir, axis_index: int) -> Optional[np.ndarray]:
    """Rotation whose column ``axis_index`` is the cylinder axis, with the smallest turn from the world frame."""
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    if a[int(np.argmax(np.abs(a)))] < 0:
        a = -a
    o1, o2 = [i for i in range(3) if i != axis_index]
    k = int(np.argmin(np.abs(a)))
    p = np.eye(3)[k] - a[k] * a
    p /= np.linalg.norm(p)
    q = np.cross(a, p)
    best = None
    for c1, c2 in ((p, q), (q, -p), (-p, -q), (-q, p)):
        m = np.zeros((3, 3))
        m[:, axis_index], m[:, o1], m[:, o2] = a, c1, c2
        if np.linalg.det(m) < 0:
            m[:, o2] = -m[:, o2]  # the other handedness: flip the second perpendicular
        if best is None or np.trace(m) > best[0] + 1e-9:
            best = (np.trace(m), m)
    m = best[1]
    for i in range(3):  # snap exact axis alignment
        m[np.abs(m[:, i]) < 1e-9, i] = 0.0
    if np.allclose(m, np.eye(3), atol=1e-6):
        m = np.eye(3)
    return _identity_or(m)


# --------------------------------------------------------------------------- mesh preparation
def _prepare(tris: np.ndarray):
    pts = tris.reshape(-1, 3)
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if diag <= 0:
        raise ValidationError("the mesh has no size")
    tol = diag * 1e-6
    keys = np.round(pts / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    verts = pts[first]
    faces = inverse.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    if len(faces):
        area2 = np.linalg.norm(
            np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]), axis=1
        )
        faces = faces[area2 > 1e-12 * diag * diag]
    if len(faces):
        # identical triangles (same winding) are duplicates; opposite windings are kept (two solids touching)
        rolled = np.where(
            (faces[:, [0]] <= faces[:, [1]]) & (faces[:, [0]] <= faces[:, [2]]),
            faces,
            np.where(faces[:, [1]] <= faces[:, [2]], faces[:, [1, 2, 0]], faces[:, [2, 0, 1]]),
        )
        _, keep = np.unique(rolled, axis=0, return_index=True)
        faces = faces[np.sort(keep)]
    if len(faces) == 0:
        raise ValidationError("every triangle is degenerate")
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
    if volume < 0:
        faces = faces[:, ::-1].copy()
    return verts, faces, diag


# --------------------------------------------------------------------------- planar regions
@dataclass
class _Region:
    faces: List[int]
    normal: np.ndarray
    loops: Optional[List[List[int]]] = None  # corner vertex ids per boundary loop (None = irregular)
    corners: Optional[List[int]] = None  # the 4 corners of a rectangle, counter-clockwise about ``normal``
    used: bool = False


def _find_regions(verts, faces, diag) -> List[_Region]:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    nrm = np.cross(b - a, c - a)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    directed: Dict[Tuple[int, int], List[int]] = {}
    for f, (i, j, k) in enumerate(faces.tolist()):
        for e in ((i, j), (j, k), (k, i)):
            directed.setdefault(e, []).append(f)
    seen = np.zeros(len(faces), dtype=bool)
    regions: List[_Region] = []
    for seed in range(len(faces)):
        if seen[seed]:
            continue
        n0, p0 = nrm[seed], verts[faces[seed, 0]]
        seen[seed] = True
        members, stack = [], [seed]
        while stack:
            f = stack.pop()
            members.append(f)
            i, j, k = faces[f].tolist()
            for (u, v) in ((i, j), (j, k), (k, i)):
                for g in directed.get((v, u), ()):
                    if seen[g] or 1.0 - float(np.dot(nrm[g], n0)) > COS_TOL:
                        continue
                    if np.abs((verts[faces[g]] - p0) @ n0).max() > PLANE_TOL * diag:
                        continue
                    seen[g] = True
                    stack.append(g)
        regions.append(_Region(members, n0.copy()))
    return regions


def _boundary_loops(region: _Region, verts, faces) -> Optional[List[List[int]]]:
    edges = set()
    for f in region.faces:
        i, j, k = faces[f].tolist()
        edges.update(((i, j), (j, k), (k, i)))
    out: Dict[int, List[int]] = {}
    for (u, v) in edges:
        if (v, u) not in edges:
            out.setdefault(u, []).append(v)
    if not out or any(len(v) != 1 for v in out.values()):
        return None  # touches itself (pinch point) or has no boundary: leave as triangles
    nxt = {u: v[0] for u, v in out.items()}
    loops, done = [], set()
    for start in nxt:
        if start in done:
            continue
        loop, cur = [], start
        while cur not in done:
            done.add(cur)
            loop.append(cur)
            cur = nxt.get(cur)
            if cur is None:
                return None
        if cur != start:
            return None
        loops.append(_drop_collinear(loop, verts))
    return loops


def _drop_collinear(loop: List[int], verts) -> List[int]:
    """Remove boundary vertices that lie on the straight line between their neighbours."""
    while len(loop) > 3:
        pts = verts[loop]
        e1 = pts - np.roll(pts, 1, axis=0)
        e2 = np.roll(pts, -1, axis=0) - pts
        l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
        cross = np.linalg.norm(np.cross(e1, e2), axis=1)
        flat = (cross <= LINE_TOL * l1 * l2) & (np.einsum("ij,ij->i", e1, e2) > 0) & (l1 > 0) & (l2 > 0)
        if not flat.any():
            break
        keep = ~flat
        if keep.sum() < 3:  # degenerate sliver: keep three so the caller rejects it as a non-rectangle
            break
        loop = [v for v, k in zip(loop, keep) if k]
    return loop


def _rectangle_corners(loop: List[int], verts) -> Optional[List[int]]:
    if len(loop) != 4:
        return None
    p = [verts[i] for i in loop]
    sides = [p[(i + 1) % 4] - p[i] for i in range(4)]
    lens = [float(np.linalg.norm(s)) for s in sides]
    if min(lens) <= 0:
        return None
    for i in range(4):
        if abs(float(np.dot(sides[i], sides[(i + 1) % 4]))) > RIGHT_TOL * lens[i] * lens[(i + 1) % 4]:
            return None
    if abs(lens[0] - lens[2]) > SIDE_TOL * max(lens[0], lens[2]) or abs(lens[1] - lens[3]) > SIDE_TOL * max(
        lens[1], lens[3]
    ):
        return None
    return list(loop)


# --------------------------------------------------------------------------- boxes
def _across(side_map, regions, a, b, normal, want_dot, tol=1e-2):
    """Region on the other side of the directed side a->b whose normal has dot ``want_dot`` with ``normal``.

    Two solids that touch share corner vertices, so one side can border several regions; the normal picks
    the right one (perpendicular for a box/cylinder wall, parallel for a cap).
    """
    for rid in side_map.get((b, a), ()):
        if not regions[rid].used and abs(float(np.dot(regions[rid].normal, normal)) - want_dot) <= tol:
            return rid
    return None


def _find_boxes(regions, rect_ids, side_map, verts) -> List[Tuple[List[int], PartSpec]]:
    found = []
    for r0 in rect_ids:
        reg0 = regions[r0]
        if reg0.used:
            continue
        group = _box_group(r0, regions, side_map)
        if group is None:
            continue
        spec = _box_spec(group, regions, verts)
        if spec is None:
            continue
        for g in group:
            regions[g].used = True
        found.append((group, spec))
    return found


def _box_group(r0, regions, side_map) -> Optional[List[int]]:
    c0 = regions[r0].corners
    around = []
    for i in range(4):
        n = _across(side_map, regions, c0[i], c0[(i + 1) % 4], regions[r0].normal, 0.0)
        if n is None or n == r0:
            return None
        around.append(n)
    if len(set(around)) != 4:
        return None
    # the opposite face borders the first neighbour on the side that is not shared with r0
    n0 = regions[around[0]].corners
    top = None
    for i in range(4):
        # n0's four sides: one with r0, two with neighbours, one with the top
        cand = _across(side_map, regions, n0[i], n0[(i + 1) % 4], regions[around[0]].normal, 0.0)
        if cand is not None and cand not in around and cand != r0:
            top = cand
    if top is None:
        return None
    group = [r0, *around, top]
    corners = set()
    for g in group:
        corners.update(regions[g].corners)
    if len(corners) != 8:
        return None
    for g in group:  # every side of every face must be shared with another face of the group
        cs = regions[g].corners
        for i in range(4):
            if not any(o in group and o != g for o in side_map.get((cs[(i + 1) % 4], cs[i]), ())):
                return None
    return group


def _box_spec(group, regions, verts) -> Optional[PartSpec]:
    ids = sorted({v for g in group for v in regions[g].corners})
    pts = verts[ids]
    centre = pts.mean(axis=0)
    c0 = regions[group[0]].corners
    u = verts[c0[1]] - verts[c0[0]]
    v = verts[c0[3]] - verts[c0[0]]
    # third edge: from a corner of face 0 to the matching corner of the neighbour sharing side c0[0]-c0[3]
    nb = [g for g in group[1:5] if c0[0] in regions[g].corners and c0[3] in regions[g].corners][0]
    nbc = regions[nb].corners
    k = nbc.index(c0[0])
    far = [x for x in (nbc[(k + 1) % 4], nbc[(k - 1) % 4]) if x != c0[3]]
    if len(far) != 1:
        return None
    w = verts[far[0]] - verts[c0[0]]
    if np.dot(w, regions[group[0]].normal) > 0:  # w must point INTO the box (normal points out)
        return None
    axes = np.column_stack([u / np.linalg.norm(u), v / np.linalg.norm(v), w / np.linalg.norm(w)])
    if np.abs(axes.T @ axes - np.eye(3)).max() > 5e-3:
        return None
    for g in group:  # every face must point away from the centre
        cs = verts[regions[g].corners]
        if np.dot(regions[g].normal, cs.mean(axis=0) - centre) <= 0:
            return None
    axes, _ = np.linalg.qr(axes)  # exact orthonormal
    axes = axes * np.sign(np.diag(axes.T @ np.column_stack([u, v, w])))
    proj = (pts - centre) @ axes
    ext = proj.max(axis=0) - proj.min(axis=0)
    orient, size = aligned_frame(axes, ext)
    mid = centre + axes @ ((proj.max(axis=0) + proj.min(axis=0)) / 2.0)
    return PartSpec(size, tuple(float(x) for x in mid), orient, CUBOID)


# --------------------------------------------------------------------------- cylinders
def _fit_circle(pts, normal):
    """Least-squares circle through points that lie in a plane; returns (centre, radius, rms residual)."""
    n = normal / np.linalg.norm(normal)
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.5:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    c0 = pts.mean(axis=0)
    x, y = (pts - c0) @ e1, (pts - c0) @ e2
    a = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    sol, *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = sol[0], sol[1]
    r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
    res = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    return c0 + cx * e1 + cy * e2, r, float(np.sqrt(np.mean(res * res))) if len(res) else 0.0


def _find_cylinders(regions, ctx, verts, min_facets, cyl_axis_index):
    found = []
    for rid, cap in enumerate(regions):
        if cap.used or cap.loops is None or len(cap.loops) != 1 or len(cap.loops[0]) < min_facets:
            continue
        spec = _cylinder_from_cap(rid, regions, ctx, verts, cyl_axis_index)
        if spec is None:
            continue
        group, part = spec
        for g in group:
            regions[g].used = True
        found.append((group, part))
    return found


def _trace_single_loop(edges) -> Optional[List[int]]:
    nxt = {}
    for u, v in edges:
        if u in nxt:
            return None
        nxt[u] = v
    if not nxt:
        return None
    start = next(iter(nxt))
    loop, cur = [], start
    while True:
        loop.append(cur)
        cur = nxt.get(cur)
        if cur is None:
            return None
        if cur == start:
            break
        if len(loop) > len(nxt):
            return None
    return loop if len(loop) == len(nxt) else None


def _cylinder_from_cap(rid, regions, ctx, verts, cyl_axis_index):
    """A cylinder is a round cap, a skin of ANY tessellation around it and a second round cap.

    The skin may be made of quads, long thin triangles or thousands of tiny ones: all that matters is that
    every skin vertex lies on the cap's circle, every skin normal points away from the axis, and the skin ends
    on the rim of one other round cap.
    """
    nrm, edge_owner, face_region, faces = ctx.nrm, ctx.edge_owner, ctx.face_region, ctx.faces
    cap = regions[rid]
    loop = cap.loops[0]
    centre, radius, resid = _fit_circle(verts[loop], cap.normal)
    if radius <= 0 or resid > CIRCLE_TOL * radius:
        return None
    d = -cap.normal / np.linalg.norm(cap.normal)  # axis, pointing from this cap into the body
    tol = 4 * CIRCLE_TOL * radius
    cap_faces = set(cap.faces)

    def skin_like(f):
        if abs(float(np.dot(nrm[f], d))) > 1e-3:
            return False
        p = verts[faces[f]] - centre
        s = p @ d
        if s.min() < -tol:
            return False
        rad = np.linalg.norm(p - np.outer(s, d), axis=1)
        if np.abs(rad - radius).max() > tol:
            return False
        mid = p.mean(axis=0)
        radial = mid - float(np.dot(mid, d)) * d
        ln = float(np.linalg.norm(radial))
        return ln > 0 and float(np.dot(nrm[f], radial)) / ln > 0.5

    skin, stack = set(), []
    m = len(loop)
    for i in range(m):
        for g in edge_owner.get((loop[(i + 1) % m], loop[i]), ()):
            if g not in cap_faces and g not in skin:
                if ctx.used_faces[g] or not skin_like(g):
                    return None
                skin.add(g)
                stack.append(g)
    while stack:
        f = stack.pop()
        i, j, k = faces[f].tolist()
        for (u, v) in ((i, j), (j, k), (k, i)):
            for g in edge_owner.get((v, u), ()):
                if g in skin or g in cap_faces or ctx.used_faces[g]:
                    continue
                if skin_like(g):
                    skin.add(g)
                    stack.append(g)
    if not skin:
        return None
    whole = skin | cap_faces
    far_edges = []
    for f in skin:
        i, j, k = faces[f].tolist()
        for (u, v) in ((i, j), (j, k), (k, i)):
            if not any(g in whole for g in edge_owner.get((v, u), ())):
                far_edges.append((u, v))
    far_loop = _trace_single_loop(far_edges)
    if far_loop is None or len(far_loop) < len(loop) // 2:
        return None
    svals = (verts[far_loop] - centre) @ d
    height = float(svals.mean())
    if height <= tol or np.abs(svals - height).max() > tol:
        return None
    if (((verts[sorted({int(v) for f in skin for v in faces[f]})] - centre) @ d).max()) > height + tol:
        return None
    # the far rim must be the whole boundary of ONE round cap, facing along the axis
    tops = set()
    for (u, v) in far_edges:
        owners = edge_owner.get((v, u), ())
        if len(owners) != 1:
            return None
        tops.add(face_region[owners[0]])
    if len(tops) != 1:
        return None
    top = tops.pop()
    tcap = regions[top]
    if top == rid or tcap.used or tcap.loops is None or len(tcap.loops) != 1:
        return None
    if set(tcap.loops[0]) != set(far_loop) or float(np.dot(tcap.normal, d)) < 0.999:
        return None
    # the skin's regions must be wholly part of the skin (no flat wall running on past the cylinder)
    touched = {face_region[f] for f in skin}
    for r in touched:
        if regions[r].used or any(f not in skin for f in regions[r].faces):
            return None
    mid = centre + d * height / 2.0
    frame = cylinder_frame(d, cyl_axis_index)
    size = [0.0, 0.0, 0.0]
    size[cyl_axis_index] = height
    for i in range(3):
        if i != cyl_axis_index:
            size[i] = 2.0 * radius
    return [rid, top, *touched], PartSpec(tuple(size), tuple(float(x) for x in mid), frame, CYLINDER)


# --------------------------------------------------------------------------- slabs
def _slab(region: _Region, verts, thickness: float, inset: bool = True) -> PartSpec:
    c = region.corners
    p = verts[c]
    u, v = p[1] - p[0], p[3] - p[0]
    lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    axes = np.column_stack([u / lu, v / lv, np.cross(u / lu, v / lv)])
    orient, size = aligned_frame(axes, (lu, lv, thickness))
    centre = p.mean(axis=0)
    if inset:  # outer face flush with the surface, the body reaches INTO the model
        centre = centre - region.normal * thickness / 2.0
    return PartSpec(size, tuple(float(x) for x in centre), orient, CUBOID)


# --------------------------------------------------------------------------- flat faces -> fewest triangles
MAX_POLY_VERTS = 1500


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_hits(p, q, a, b) -> bool:
    """True if segments p-q and a-b cross (shared end points do not count)."""
    d1, d2 = _cross2(p, q, a), _cross2(p, q, b)
    d3, d4 = _cross2(a, b, p), _cross2(a, b, q)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _point_in_poly(pt, poly) -> bool:
    inside, n = False, len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[1] > pt[1]) != (b[1] > pt[1]) and pt[0] < (b[0] - a[0]) * (pt[1] - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
    return inside


def _bridge_holes(outer: List[int], holes: List[List[int]], p2) -> Optional[List[int]]:
    poly = list(outer)
    for hole in sorted(holes, key=lambda h: -max(p2[v][0] for v in h)):
        others = [h for h in holes if h is not hole]
        pairs = sorted(
            ((hi, pi) for hi in range(len(hole)) for pi in range(len(poly))),
            key=lambda t: (p2[hole[t[0]]][0] - p2[poly[t[1]]][0]) ** 2 + (p2[hole[t[0]]][1] - p2[poly[t[1]]][1]) ** 2,
        )
        for hi, pi in pairs[:400]:
            a, b = p2[hole[hi]], p2[poly[pi]]
            if a[0] == b[0] and a[1] == b[1]:
                continue
            segs = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
            for h in holes:
                segs += [(h[i], h[(i + 1) % len(h)]) for i in range(len(h))]
            if any(_seg_hits(a, b, p2[s], p2[t]) for s, t in segs):
                continue
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if not _point_in_poly(mid, [p2[v] for v in poly]):
                continue
            if any(_point_in_poly(mid, [p2[v] for v in o]) for o in others):
                continue
            poly = poly[: pi + 1] + hole[hi:] + hole[:hi] + [hole[hi], poly[pi]] + poly[pi + 1 :]
            break
        else:
            return None
    return poly


def _ear_clip(poly: List[int], p2) -> Optional[List[Tuple[int, int, int]]]:
    idx = list(poly)
    out = []
    guard = 0
    while len(idx) > 3:
        n = len(idx)
        ear = None
        for k in range(n):
            ia, ib, ic = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = p2[ia], p2[ib], p2[ic]
            if _cross2(a, b, c) <= 1e-14:
                continue
            ok = True
            for j in idx:
                if j in (ia, ib, ic):
                    continue
                q = p2[j]
                if (q[0] == a[0] and q[1] == a[1]) or (q[0] == b[0] and q[1] == b[1]) or (q[0] == c[0] and q[1] == c[1]):
                    continue
                if _cross2(a, b, q) >= 0 and _cross2(b, c, q) >= 0 and _cross2(c, a, q) >= 0:
                    ok = False
                    break
            if ok:
                ear = k
                break
        if ear is None:
            # degenerate (collinear) corner: drop it if it adds no area, else give up
            for k in range(n):
                if abs(_cross2(p2[idx[k - 1]], p2[idx[k]], p2[idx[(k + 1) % n]])) <= 1e-14:
                    ear = -k - 1
                    break
            if ear is None:
                return None
            del idx[-ear - 1]
        else:
            out.append((idx[ear - 1], idx[ear], idx[(ear + 1) % n]))
            del idx[ear]
        guard += 1
        if guard > 4 * len(poly) + 10:
            return None
    if _cross2(p2[idx[0]], p2[idx[1]], p2[idx[2]]) > 1e-14:
        out.append((idx[0], idx[1], idx[2]))
    return out


def _retriangulate(region: _Region, verts, faces) -> Optional[np.ndarray]:
    """The region redrawn from its outline alone with the fewest triangles; None if that is no saving."""
    if region.loops is None or len(region.faces) < 2:
        return None
    total = sum(len(lp) for lp in region.loops)
    if total > MAX_POLY_VERTS or total - 2 + 2 * (len(region.loops) - 1) >= len(region.faces):
        return None
    n = region.normal / np.linalg.norm(region.normal)
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.5:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    used_ids = {v for lp in region.loops for v in lp}
    o = verts[region.loops[0][0]]
    raw = {v: (float((verts[v] - o) @ e1), float((verts[v] - o) @ e2)) for v in used_ids}
    sc = max(max(abs(c) for xy in raw.values() for c in xy), 1e-300)
    p2 = {v: (xy[0] / sc, xy[1] / sc) for v, xy in raw.items()}  # unit scale so the epsilons mean the same everywhere

    def area(lp):
        return 0.5 * sum(p2[lp[i]][0] * p2[lp[(i + 1) % len(lp)]][1] - p2[lp[(i + 1) % len(lp)]][0] * p2[lp[i]][1] for i in range(len(lp)))

    areas = [area(lp) for lp in region.loops]
    outers = [lp for lp, ar in zip(region.loops, areas) if ar > 0]
    holes = [lp for lp, ar in zip(region.loops, areas) if ar < 0]
    if len(outers) != 1:
        return None
    poly = _bridge_holes(outers[0], holes, p2) if holes else list(outers[0])
    if poly is None:
        return None
    tris = _ear_clip(poly, p2)
    if tris is None or len(tris) >= len(region.faces):
        return None
    want = sum(areas)
    got = sum(abs(_cross2(p2[a], p2[b], p2[c])) / 2 for a, b, c in tris)
    if abs(got - want) > 1e-6 * abs(want) + 1e-12:
        return None
    return np.asarray(tris, dtype=np.int64)


class _Ctx:
    pass


# --------------------------------------------------------------------------- entry point
def recognize_shapes(
    tris: np.ndarray,
    thickness: float = 0.2,
    min_cylinder_facets: int = 12,
    cylinder_axis: str = "x",
    boxes: bool = True,
    cylinders: bool = True,
    slabs: bool = True,
    inset: bool = True,
    simplify_faces: bool = True,
    progress: Optional[Callable[[float], None]] = None,
) -> Recognition:
    """Split a triangle soup (T,3,3) into boxes, cylinders, rectangle slabs and leftover triangles.

    ``simplify_faces`` redraws every other flat face (any number of coplanar triangles) from its outline with
    the fewest triangles, so messy tessellation does not cost parts.  ``inset`` puts slabs behind the surface.
    """
    tris = np.asarray(tris, dtype=float)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValidationError("expected a non-empty list of triangles")
    if thickness <= 0:
        raise ValidationError("thickness must be positive")
    if min_cylinder_facets < 5:
        raise ValidationError("a cylinder needs at least 5 sides")
    if cylinder_axis not in ("x", "y", "z"):
        raise ValidationError("cylinder axis must be x, y or z")
    tick = progress or (lambda f: None)
    verts, faces, diag = _prepare(tris)
    regions = _find_regions(verts, faces, diag)
    tick(0.4)
    ctx = _Ctx()
    ctx.faces = faces
    a_, b_, c_ = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    nrm = np.cross(b_ - a_, c_ - a_)
    ctx.nrm = nrm / np.linalg.norm(nrm, axis=1)[:, None]
    ctx.face_region = np.zeros(len(faces), dtype=np.int64)
    for rid, reg in enumerate(regions):
        ctx.face_region[reg.faces] = rid
    ctx.edge_owner = {}
    for f, (i, j, k) in enumerate(faces.tolist()):
        for e in ((i, j), (j, k), (k, i)):
            ctx.edge_owner.setdefault(e, []).append(f)
    ctx.used_faces = np.zeros(len(faces), dtype=bool)

    rect_ids = []
    for rid, reg in enumerate(regions):
        if len(reg.faces) < 2:  # a lone triangle is neither a rectangle nor a cap: nothing to trace
            continue
        reg.loops = _boundary_loops(reg, verts, faces)
        if reg.loops is not None and len(reg.loops) == 1:
            reg.corners = _rectangle_corners(reg.loops[0], verts)
            if reg.corners is not None:
                rect_ids.append(rid)
    side_map: Dict[Tuple[int, int], List[int]] = {}
    for rid, reg in enumerate(regions):
        if reg.corners is not None:
            cs = reg.corners
            for i in range(4):
                side_map.setdefault((cs[i], cs[(i + 1) % 4]), []).append(rid)
    tick(0.6)

    parts: List[PartSpec] = []
    notes: List[str] = []
    n_box = n_cyl = n_slab = n_poly = saved = 0
    if boxes:
        for _, spec in _find_boxes(regions, rect_ids, side_map, verts):
            parts.append(spec)
            n_box += 1
    for reg in regions:
        if reg.used:
            ctx.used_faces[reg.faces] = True
    if cylinders:
        for group, spec in _find_cylinders(regions, ctx, verts, min_cylinder_facets, "xyz".index(cylinder_axis)):
            parts.append(spec)
            n_cyl += 1
            for g in group:
                ctx.used_faces[regions[g].faces] = True
    tick(0.8)
    left_faces: List[int] = []
    extra: List[np.ndarray] = []
    for rid, reg in enumerate(regions):
        if reg.used:
            continue
        if slabs and reg.corners is not None:
            parts.append(_slab(reg, verts, thickness, inset))
            n_slab += 1
            continue
        new = _retriangulate(reg, verts, faces) if simplify_faces else None
        if new is not None:
            extra.append(verts[new])
            n_poly += 1
            saved += len(reg.faces) - len(new)
        else:
            left_faces.extend(reg.faces)
    pieces = ([verts[faces[left_faces]]] if left_faces else []) + extra
    leftover = np.concatenate(pieces) if pieces else np.zeros((0, 3, 3))
    if n_poly:
        notes.append(f"{n_poly} flat face(s) redrawn from their outline: {saved} triangle(s) saved")
    tick(1.0)
    return Recognition(parts, leftover, n_box, n_cyl, n_slab, len(faces), n_poly, saved, notes)
