"""STL import: mesh -> voxel grid -> merged cuboids.

No GUI or model dependency.  Steps:
  1. parse_stl      binary or ASCII STL -> (T, 3, 3) triangles
  2. to_y_up        STL files are usually Z-up; convert to the app's Y-up frame
  3. voxelize       SOLID: ray-cast parity along Y for every voxel column (needs a closed mesh)
     voxelize_surface  SHELL: every voxel a triangle passes through (works on open meshes and even
                       a single triangle; the inside stays hollow)
  4. greedy_boxes   merge filled voxels into as few boxes as a greedy sweep finds
  5. import_stl     everything together; boxes come back as (size, centre) in model units

Limits (be aware):
  * Output is a staircase approximation made of CUBOIDS ONLY.  Slopes are not turned into wedges
    (triangle_wedges.py does that).
  * Solid mode: the mesh should be closed (watertight).  Open or self-intersecting meshes give ragged
    results; the number of suspicious columns is reported.  Shell mode has no such requirement.
  * Part count is capped; exceeding it raises an error instead of silently dropping geometry.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from mesh_simplify import reduce_triangles, sub_progress
from validation import ValidationError

MAX_DIVISIONS = 96
_ASCII_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", re.IGNORECASE)


# ------------------------------------------------------------------ parsing
def parse_stl_bytes(data: bytes) -> np.ndarray:
    """Return triangles as an (T, 3, 3) float array. Accepts binary and ASCII STL."""
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * count == len(data):  # exact size match = binary (even if header says 'solid')
            if count == 0:
                raise ValidationError("STL contains no triangles")
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            tris = np.frombuffer(data, dtype=dtype, count=count, offset=84)["v"].astype(float)
            return _check(tris)
    matches = _ASCII_VERTEX.findall(data)
    if matches and len(matches) % 3 == 0:
        try:
            verts = np.array([[float(x) for x in m] for m in matches], dtype=float)
        except ValueError:
            raise ValidationError("STL contains unreadable numbers") from None
        return _check(verts.reshape(-1, 3, 3))
    raise ValidationError("not a valid STL file (neither binary nor ASCII)")


def _check(tris: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(tris)):
        raise ValidationError("STL contains non-finite coordinates")
    if len(tris) == 0:
        raise ValidationError("STL contains no triangles")
    return tris


def parse_stl(path) -> np.ndarray:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ValidationError(f"cannot read file: {exc}") from None
    return parse_stl_bytes(data)


def to_y_up(tris: np.ndarray, up_axis: str) -> np.ndarray:
    """Convert to the app's Y-up, right-handed frame.

    'z': (x, y, z) -> (x, z, -y)  (proper rotation, no mirroring)
    'y': unchanged
    """
    up_axis = up_axis.lower()
    if up_axis == "y":
        return tris.copy()
    if up_axis == "z":
        return np.stack([tris[..., 0], tris[..., 2], -tris[..., 1]], axis=-1)
    raise ValidationError("up axis must be 'y' or 'z'")


# ------------------------------------------------------------------ voxelization
@dataclass
class VoxelGrid:
    filled: np.ndarray  # bool (nx, ny, nz)
    origin: np.ndarray  # world min corner of voxel (0,0,0)
    voxel: float  # cubic voxel edge in the mesh's own units
    suspect_columns: int = 0  # columns whose ray hit an odd number of triangles


def voxelize(tris: np.ndarray, divisions: int, progress: Optional[Callable[[float], None]] = None) -> VoxelGrid:
    if not 1 <= divisions <= MAX_DIVISIONS:
        raise ValidationError(f"divisions must be between 1 and {MAX_DIVISIONS}")
    lo, hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
    extent = hi - lo
    longest = float(extent.max())
    if longest <= 0:
        raise ValidationError("the mesh has no size")
    voxel = longest / divisions
    shape = tuple(max(1, int(math.ceil(e / voxel - 1e-9))) for e in extent)
    nx, ny, nz = shape
    filled = np.zeros(shape, dtype=bool)

    ax, ay, az = tris[:, 0, 0], tris[:, 0, 1], tris[:, 0, 2]
    bx, by, bz = tris[:, 1, 0], tris[:, 1, 1], tris[:, 1, 2]
    cx, cy, cz = tris[:, 2, 0], tris[:, 2, 1], tris[:, 2, 2]
    den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz)
    ok = np.abs(den) > 1e-12  # triangles seen edge-on from above cannot be hit
    ax, ay, az, bx, by, bz, cx, cy, cz, den = (arr[ok] for arr in (ax, ay, az, bx, by, bz, cx, cy, cz, den))
    xmin, xmax = np.minimum(np.minimum(ax, bx), cx), np.maximum(np.maximum(ax, bx), cx)
    zmin, zmax = np.minimum(np.minimum(az, bz), cz), np.maximum(np.maximum(az, bz), cz)

    ycentres = lo[1] + (np.arange(ny) + 0.5) * voxel
    suspect = 0
    # tiny irrational offsets keep rays off shared triangle edges
    jx, jz = voxel * 1.618e-4, voxel * 2.414e-4
    for i in range(nx):
        px = lo[0] + (i + 0.5) * voxel + jx
        in_x = (xmin <= px) & (xmax >= px)
        for k in range(nz):
            pz = lo[2] + (k + 0.5) * voxel + jz
            m = in_x & (zmin <= pz) & (zmax >= pz)
            if not m.any():
                continue
            l1 = ((bz[m] - cz[m]) * (px - cx[m]) + (cx[m] - bx[m]) * (pz - cz[m])) / den[m]
            l2 = ((cz[m] - az[m]) * (px - cx[m]) + (ax[m] - cx[m]) * (pz - cz[m])) / den[m]
            l3 = 1.0 - l1 - l2
            hit = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            if not hit.any():
                continue
            ys = np.sort(l1[hit] * ay[m][hit] + l2[hit] * by[m][hit] + l3[hit] * cy[m][hit])
            if len(ys) % 2:
                suspect += 1
                ys = ys[: len(ys) - 1]
            for y0, y1 in zip(ys[0::2], ys[1::2]):
                filled[i, (ycentres >= y0) & (ycentres < y1), k] = True
        if progress:
            progress((i + 1) / nx)
    return VoxelGrid(filled, lo, voxel, suspect)


def _triangle_hits_cubes(tri: np.ndarray, centres: np.ndarray, half: float) -> np.ndarray:
    """Mask of the axis-aligned cubes (given centres, half edge ``half``) that touch triangle ``tri``.

    Separating-axis test (Akenine-Moller): box face normals, the triangle plane and the nine
    edge x axis cross products.  Touching counts as hitting.
    """
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    if not np.any(n):  # zero-area triangle
        return np.zeros(len(centres), dtype=bool)
    rel = tri[None, :, :] - centres[:, None, :]  # (M, 3 corners, 3) relative to each cube centre
    # 1. box face normals: bounding box of the triangle against the cube
    ok = (rel.max(axis=1) >= -half).all(axis=1) & (rel.min(axis=1) <= half).all(axis=1)
    # 2. the triangle's plane against the cube
    ok &= np.abs(rel[:, 0, :] @ n) <= half * np.abs(n).sum()
    sel = np.flatnonzero(ok)
    rel = rel[sel]
    # 3. nine cross-product axes (cube edge direction x triangle edge)
    edges = (tri[1] - tri[0], tri[2] - tri[1], tri[0] - tri[2])
    for edge in edges:
        for axis in np.eye(3):
            a = np.cross(axis, edge)
            if not np.any(a) or len(sel) == 0:
                continue
            p = rel @ a  # (M, 3) projections of the corners
            r = half * np.abs(a).sum()
            keep = (p.max(axis=1) >= -r) & (p.min(axis=1) <= r)
            sel, rel = sel[keep], rel[keep]
    out = np.zeros(len(centres), dtype=bool)
    out[sel] = True
    return out


def voxelize_surface(tris: np.ndarray, divisions: int, progress: Optional[Callable[[float], None]] = None) -> VoxelGrid:
    """Voxels that the triangles pass through (a hollow shell).  No closed mesh needed."""
    if not 1 <= divisions <= MAX_DIVISIONS:
        raise ValidationError(f"divisions must be between 1 and {MAX_DIVISIONS}")
    lo, hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
    extent = hi - lo
    longest = float(extent.max())
    if longest <= 0:
        raise ValidationError("the mesh has no size")
    voxel = longest / divisions
    shape = tuple(max(1, int(math.ceil(e / voxel - 1e-9))) for e in extent)  # same grid as voxelize()
    last = np.array(shape) - 1
    filled = np.zeros(shape, dtype=bool)
    half = voxel / 2.0 * (1.0 + 1e-9)  # tiny margin so triangles lying exactly on a voxel face still count
    total = len(tris)
    for t, tri in enumerate(tris):
        first = np.clip(np.floor((tri.min(axis=0) - lo) / voxel - 1e-9).astype(int), 0, last)
        stop = np.clip(np.floor((tri.max(axis=0) - lo) / voxel + 1e-9).astype(int), 0, last)
        ranges = [np.arange(first[a], stop[a] + 1) for a in range(3)]
        idx = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
        centres = lo + (idx + 0.5) * voxel
        hit = idx[_triangle_hits_cubes(tri, centres, half)]
        filled[hit[:, 0], hit[:, 1], hit[:, 2]] = True
        if progress and (t % 20 == 0 or t == total - 1):
            progress((t + 1) / total)
    return VoxelGrid(filled, lo, voxel, 0)


# ------------------------------------------------------------------ box merging
def greedy_boxes(filled: np.ndarray) -> List[Tuple[int, int, int, int, int, int]]:
    """Cover every filled voxel exactly once with boxes (i0,j0,k0,i1,j1,k1), ends exclusive."""
    nx, ny, nz = filled.shape
    free = filled.copy()
    boxes = []
    for j in range(ny):
        for k in range(nz):
            for i in range(nx):
                if not free[i, j, k]:
                    continue
                i1 = i + 1
                while i1 < nx and free[i1, j, k]:
                    i1 += 1
                k1 = k + 1
                while k1 < nz and free[i:i1, j, k1].all():
                    k1 += 1
                j1 = j + 1
                while j1 < ny and free[i:i1, j1, k:k1].all():
                    j1 += 1
                free[i:i1, j:j1, k:k1] = False
                boxes.append((i, j, k, i1, j1, k1))
    return boxes


# ------------------------------------------------------------------ public entry point
@dataclass
class ImportResult:
    parts: List[Tuple[tuple, tuple]]  # (size, centre) in model units, min corner at the origin
    triangles: int
    voxels: int
    suspect_columns: int
    overall_size: tuple
    notes: List[str] = field(default_factory=list)


def import_stl(
    path=None,
    divisions: int = 24,
    target_size: float = 40.0,
    up_axis: str = "z",
    max_parts: int = 300,
    progress: Optional[Callable[[float], None]] = None,
    triangles: Optional[np.ndarray] = None,
    surface_only: bool = False,
    reduce_to: Optional[int] = None,
    max_error: Optional[float] = None,
) -> ImportResult:
    """``surface_only=False``: solid fill (closed mesh).  ``True``: hollow shell of the triangles.

    ``reduce_to`` / ``max_error`` first decimate the mesh (see mesh_simplify.py); 0 or None = off.
    Fewer triangles make the shell voxeliser faster; the solid one does not depend on the count.
    """
    if not (isinstance(target_size, (int, float)) and math.isfinite(target_size) and target_size > 0):
        raise ValidationError("target size must be a positive number")
    if max_parts < 1:
        raise ValidationError("part cap must be at least 1")
    if triangles is None and path is None:
        raise ValidationError("give either an STL path or triangles")
    tris = parse_stl(path) if triangles is None else np.asarray(triangles, dtype=float)
    reducing = bool(reduce_to or max_error)
    tris, reduced_note = reduce_triangles(
        tris, reduce_to, max_error, sub_progress(progress, 0.0, 0.3) if reducing else None
    )
    voxelizer = voxelize_surface if surface_only else voxelize
    grid = voxelizer(to_y_up(tris, up_axis), int(divisions), sub_progress(progress, 0.3, 1.0) if reducing else progress)
    if not grid.filled.any():
        raise ValidationError(
            "no voxels were created; every triangle has zero area"
            if surface_only
            else "no voxels were filled; the mesh may be open (not watertight) or too thin for this resolution"
        )
    boxes = greedy_boxes(grid.filled)
    if len(boxes) > max_parts:
        raise ValidationError(
            f"{len(boxes)} parts would be created, above the cap of {max_parts} "
            f"({len(boxes) * 4} commands). Lower the resolution or raise the cap."
        )
    edge = target_size / int(divisions)
    parts = []
    for i0, j0, k0, i1, j1, k1 in boxes:
        size = ((i1 - i0) * edge, (j1 - j0) * edge, (k1 - k0) * edge)
        centre = ((i0 + i1) / 2 * edge, (j0 + j1) / 2 * edge, (k0 + k1) / 2 * edge)
        parts.append((size, centre))
    nx, ny, nz = grid.filled.shape
    notes = [f"grid {nx}x{ny}x{nz}, voxel edge {edge:.4g} model units"]
    if reduced_note:
        notes.insert(0, reduced_note)
    if surface_only:
        notes.append("hollow shell: only voxels touched by a triangle")
    if grid.suspect_columns:
        notes.append(f"{grid.suspect_columns} columns hit an odd number of surfaces: the mesh is probably not closed")
    return ImportResult(
        parts=parts,
        triangles=len(tris),
        voxels=int(grid.filled.sum()),
        suspect_columns=grid.suspect_columns,
        overall_size=(nx * edge, ny * edge, nz * edge),
        notes=notes,
    )
