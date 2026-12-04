"""Triangle mesh -> wedges (instead of voxelising).

Every mesh triangle is rebuilt as a thin slab made of TWO right-triangular wedges
(one wedge when the triangle already has a right angle).

Construction
  * The longest edge A-B is the base.  The foot H of the altitude from C splits the triangle into
    two RIGHT triangles A-H-C and B-H-C, both with the right angle at H.
  * A wedge is a right triangle (two legs) extruded by a small thickness.  Its legs run along two
    bounding-box axes ("horizontal" and local up = Y); the third axis is the thin one.  Which axis is
    which, and on which side the right angle sits, follows config.WedgeConfig.high_side exactly as
    geometry.wedge_mesh draws it (see _WEDGE_FRAME).
  * The orientation of each wedge is an exact rotation MATRIX (columns = the wedge's local axes in
    world space).  No Euler angles are computed here.  The model stores the matrix and converts it to
    the console's Euler convention only at export (model.resolve_model), so the preview and the
    exported commands use the same orientation and the rotation convention can still be changed.
  * With ``inset`` (default) the slab sits BEHIND the face, so its outer face is the surface and the
    thickness reaches into the model; neighbouring faces then meet flush on the outside and overlap
    inside.  Without it the slab is centred on the face plane.

Limits
  * Thickness cannot be zero: every face becomes a slab of ``thickness`` model units.
  * The wedge axes per high side are an ASSUMPTION about the console (config.UNVERIFIED_ASSUMPTIONS).
    Choose the right "Wedge vertical face on" setting BEFORE importing: it decides which size
    component is the thickness, so it cannot be changed afterwards without re-importing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from config import WEDGE
from mesh_simplify import reduce_triangles, sub_progress
from parts import PartSpec
from shape_recognition import recognize_shapes
from stl_import import parse_stl, to_y_up
from validation import ValidationError

UP = 1  # index of the vertical axis

# high_side -> (thin axis, horizontal-leg axis, side of the right angle along that axis)
# Derived from geometry.wedge_mesh: the unit prism has its triangle in the y/z plane with the right
# angle at (y=-0.5, z=+0.5); a quarter turn about Y per step moves it to the other high sides.
_WEDGE_FRAME = {
    "+z": (0, 2, 1),
    "-z": (0, 2, -1),
    "+x": (2, 0, 1),
    "-x": (2, 0, -1),
}


WedgeSpec = PartSpec  # kept for older imports; a wedge is a PartSpec with kind "wedge"


@dataclass
class TriangleImportResult:
    parts: List[PartSpec]
    triangles: int
    skipped: int  # degenerate / sliver triangles that produced no wedge
    overall_size: tuple  # size of the scaled mesh
    notes: List[str] = field(default_factory=list)
    boxes: int = 0  # whole boxes recognised (1 cuboid each)
    cylinders: int = 0  # whole cylinders recognised (1 cylinder each)
    slabs: int = 0  # flat rectangles (1 thin cuboid each)
    wedges: int = 0  # wedges made from the remaining triangles


def build_wedge(corner, leg_h, leg_up, thickness: float, high_side: str = "+z") -> WedgeSpec:
    """Wedge whose right-angle corner is ``corner``.

    ``leg_h`` is the leg along the wedge's horizontal axis, ``leg_up`` the leg along its local up axis.
    The legs must be perpendicular.
    """
    if high_side not in _WEDGE_FRAME:
        raise ValidationError(f"unknown wedge high side: {high_side}")
    corner = np.asarray(corner, dtype=float)
    leg_h = np.asarray(leg_h, dtype=float)
    leg_up = np.asarray(leg_up, dtype=float)
    len_h, len_up = float(np.linalg.norm(leg_h)), float(np.linalg.norm(leg_up))
    if len_h <= 0 or len_up <= 0:
        raise ValidationError("wedge legs must have a length")
    if abs(float(np.dot(leg_h, leg_up))) > 1e-6 * len_h * len_up:
        raise ValidationError("wedge legs must be perpendicular")
    d_h = leg_h / len_h
    d_up = leg_up - np.dot(leg_up, d_h) * d_h  # remove the last floating point error
    d_up /= np.linalg.norm(d_up)

    thin, horiz, sigma = _WEDGE_FRAME[high_side]
    cols = [None, None, None]
    # The right angle sits on the ``sigma`` side of the horizontal axis and the leg runs toward -sigma.
    cols[horiz] = -sigma * d_h
    cols[UP] = d_up
    # Third axis from the cyclic rule x = y*z, y = z*x, z = x*y, which keeps the matrix right-handed.
    cols[thin] = np.cross(cols[1], cols[2]) if thin == 0 else np.cross(cols[0], cols[1])
    rot = np.column_stack(cols)

    size = [0.0, 0.0, 0.0]
    size[thin], size[horiz], size[UP] = float(thickness), len_h, len_up
    # The right-angle vertex in the wedge's own bounding-box frame (centre = origin).
    local_corner = np.zeros(3)
    local_corner[horiz] = sigma * len_h / 2.0
    local_corner[UP] = -len_up / 2.0
    centre = corner - rot @ local_corner
    return PartSpec(tuple(size), tuple(float(v) for v in centre), rot, WEDGE)


def triangle_to_wedges(
    a,
    b,
    c,
    thickness: float,
    high_side: str = "+z",
    min_leg: float = 1e-3,
    single_for_right: bool = True,
    right_tol: float = 1e-6,
    inset: bool = False,
) -> List[WedgeSpec]:
    """Wedges that tile the triangle a-b-c: two normally, one for a right triangle, none if degenerate.

    ``inset`` sinks the slab behind the face (against the a->b->c winding normal) so its outer face is the
    surface itself instead of straddling it.
    """
    pts = [np.asarray(v, dtype=float) for v in (a, b, c)]
    if inset:
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        ln = float(np.linalg.norm(n))
        if ln > 0:
            shift = -n / ln * thickness / 2.0
            pts = [p + shift for p in pts]

    if single_for_right:
        for i in range(3):
            q, p, r = pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]
            e1, e2 = p - q, r - q
            l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
            if l1 > min_leg and l2 > min_leg and abs(float(np.dot(e1, e2))) <= right_tol * l1 * l2:
                return [build_wedge(q, e1, e2, thickness, high_side)]

    lengths = [float(np.linalg.norm(pts[(i + 1) % 3] - pts[i])) for i in range(3)]
    i = int(np.argmax(lengths))
    base_a, base_b, apex = pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]
    base = lengths[i]
    if base <= min_leg:
        return []
    u = (base_b - base_a) / base
    t = float(np.dot(apex - base_a, u))
    foot = base_a + t * u
    up = apex - foot
    if float(np.linalg.norm(up)) <= min_leg:  # zero-area or sliver triangle
        return []
    out = []
    for end, length in ((base_a, t), (base_b, base - t)):
        if length > min_leg:
            out.append(build_wedge(foot, end - foot, up, thickness, high_side))
    return out


def shift_to_origin(parts: List[PartSpec]) -> List[PartSpec]:
    """Translate so the minimum corner of the UNROTATED bounding boxes is the origin.

    That corner is the model anchor (Model.anchor), so with Start = (0, 0, 0) the exported coordinates
    equal the coordinates stored in the model.
    """
    if not parts:
        return []
    mins = np.min([np.asarray(p.position) - np.asarray(p.size) / 2.0 for p in parts], axis=0)
    return [
        PartSpec(p.size, tuple(float(v) for v in np.asarray(p.position) - mins), p.orientation, p.kind)
        for p in parts
    ]


def _unrotated_mins(parts: List[PartSpec]):
    return np.min([np.asarray(p.position) - np.asarray(p.size) / 2.0 for p in parts], axis=0)


def import_triangles(
    path=None,
    target_size: float = 40.0,
    up_axis: str = "z",
    thickness: float = 0.2,
    high_side: str = "+z",
    max_parts: int = 300,
    min_leg: float = 0.05,
    single_wedge_for_right_triangles: bool = True,
    progress: Optional[Callable[[float], None]] = None,
    triangles: Optional[np.ndarray] = None,
    reduce_to: Optional[int] = None,
    max_error: Optional[float] = None,
    recognize: bool = False,
    min_cylinder_facets: int = 12,
    cylinder_axis: str = "x",
    inset: bool = True,
) -> TriangleImportResult:
    """Mesh -> cuboids / cylinders / wedges.

    ``recognize`` first pulls out whole boxes (1 cuboid), whole cylinders (1 cylinder) and flat
    rectangles (1 thin cuboid); only the remaining triangles become wedges (2 wedges = 8 commands each).
    ``reduce_to`` / ``max_error`` decimate those REMAINING triangles (0 or None = off).
    """
    for name, value in (("target size", target_size), ("thickness", thickness), ("minimum leg", min_leg)):
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
            raise ValidationError(f"{name} must be a positive number")
    if max_parts < 1:
        raise ValidationError("part cap must be at least 1")
    tris = parse_stl(path) if triangles is None else np.asarray(triangles, dtype=float)
    reducing = bool(reduce_to or max_error)
    # progress budget: recognition, then reduction, then building the wedges
    r_end = 0.3 if recognize else 0.0
    d_end = r_end + (0.3 if reducing else 0.0)
    stages = [0.0, r_end, d_end, 1.0]
    tris = to_y_up(tris, up_axis)
    flat = tris.reshape(-1, 3)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    longest = float((hi - lo).max())
    if longest <= 0:
        raise ValidationError("the mesh has no size")
    scale = target_size / longest
    tris = (tris - lo) * scale
    n_in = len(tris)
    a_, b_, c_ = tris[:, 0], tris[:, 1], tris[:, 2]
    if float(np.einsum("ij,ij->i", a_, np.cross(b_, c_)).sum()) < 0:  # inside-out winding: make normals point out
        tris = tris[:, ::-1].copy()

    solids: List[PartSpec] = []
    notes: List[str] = []
    boxes = cylinders = slabs = 0
    if recognize:
        rec = recognize_shapes(
            tris, thickness, min_cylinder_facets, cylinder_axis, inset=inset, progress=sub_progress(progress, stages[0], stages[1])
        )
        solids, tris = rec.parts, rec.leftover
        boxes, cylinders, slabs = rec.boxes, rec.cylinders, rec.slabs
        notes.append(f"recognised {boxes} box(es), {cylinders} cylinder(s), {slabs} flat rectangle(s)")
        notes.extend(rec.notes)
    n_left = len(tris)
    reduced_note = None
    if n_left and reducing:
        tris, reduced_note = reduce_triangles(tris, reduce_to, max_error, sub_progress(progress, stages[1], stages[2]))
        if reduced_note:
            notes.append(reduced_note)
    wedge_progress = sub_progress(progress, stages[2], stages[3])

    n = len(tris)
    wedge_parts: List[PartSpec] = []
    skipped = 0
    for k, tri in enumerate(tris):
        wedges = triangle_to_wedges(
            tri[0], tri[1], tri[2], thickness, high_side, min_leg, single_wedge_for_right_triangles, inset=inset
        )
        if not wedges:
            skipped += 1
        wedge_parts.extend(wedges)
        if len(solids) + len(wedge_parts) > max_parts:
            lead = (
                f"the mesh has {n} triangles and needs more than {max_parts} wedges (4 commands each)."
                if not solids
                else f"the model needs more than {max_parts} parts: {len(solids)} boxes/cylinders/slabs plus "
                f"{n} triangles left over (2 wedges each)."
            )
            raise ValidationError(
                f"{lead} Lower 'Reduce to N triangles' (about {max_parts // 2} fit), "
                f"turn on box/cylinder detection, or raise the part cap."
            )
        if wedge_progress and (k % 50 == 0 or k == n - 1):
            wedge_progress((k + 1) / n)
    parts = solids + wedge_parts
    if not parts:
        raise ValidationError(
            "no parts were created: every triangle was degenerate or smaller than the minimum leg length"
        )
    if len(solids) > max_parts:
        raise ValidationError(f"the model needs {len(solids)} boxes/cylinders/slabs, more than the part cap {max_parts}")
    parts = shift_to_origin(parts)
    if recognize:
        notes.append(f"{n_in} triangles -> {len(parts)} parts ({len(solids)} cuboids/cylinders + {len(wedge_parts)} wedges from {n} triangles)")
    else:
        notes.append(f"{n_in} triangles -> {len(parts)} wedges, mesh scaled x{scale:.4g}, thickness {thickness:g}")
    if recognize:
        notes.append(f"mesh scaled x{scale:.4g}, thickness {thickness:g}")
    if skipped:
        notes.append(f"{skipped} degenerate/sliver triangles were left out")
    return TriangleImportResult(
        parts=parts,
        triangles=n,
        skipped=skipped,
        overall_size=tuple(float(v) for v in (hi - lo) * scale),
        notes=notes,
        boxes=boxes,
        cylinders=cylinders,
        slabs=slabs,
        wedges=len(wedge_parts),
    )
