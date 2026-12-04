"""Random low-poly terrain SHELL for the shape builder (pure maths, no GUI).

You give the volume the terrain must fit in (a cuboid: width x height x depth), how many polygons you want,
and whether it is built from WEDGES or CUBOIDS.  Only the top surface is made (a shell, no walls or floor).

  * "wedge"   -> every surface triangle is tiled exactly by 1-2 wedges (triangle_wedges.triangle_to_wedges).
                 The polygon count is the number of TRIANGLES; parts ~ 2 x triangles.
  * "cuboid"  -> every surface cell is ONE thin cuboid tilted to the cell's best-fit plane.  The polygon count
                 is the number of CELLS (= cuboids).  Neighbouring slabs overlap a little so no gaps show.

Same conventions as the rest of the tool: Y is up, position = bounding-box centre, size = full extents,
orientations are exact matrices (Shape.orientation) that the model turns into console rx/ry/rz at export.

The surface is fractal value noise (seeded, so the same seed always gives the same terrain), optionally with
jittered interior vertices for an irregular "real" low-poly look.  The surface always stays inside the volume:
x in [-W/2, W/2] and z in [-D/2, D/2] around the centre, y between the floor and the top of the volume.
Slabs and wedges are sunk BEHIND the surface (their top face is the surface).  So that every part really stays
inside your cuboid, the floor is raised by one slab thickness and the outline is pulled in by the little that a
sunk slab leans out sideways on a slope (reported in ``TerrainResult.margin``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from triangle_wedges import triangle_to_wedges
from validation import ValidationError, parse_float

WEDGE_KIND = "wedge"
CUBOID_KIND = "cuboid"
KINDS = (WEDGE_KIND, CUBOID_KIND)
COLOUR_MODES = ("height", "single")
LANDFORMS = ("rolling", "mountains", "plateau", "island")
BIOMES = ("temperate", "desert", "alpine", "volcanic", "tropical")
MAX_PARTS = 100_000
MAX_JITTER = 0.35  # of a cell; more can fold triangles over
OCTAVES = 4
# low (valley) -> high (peak)
BIOME_PALETTES = {
    "temperate": ((74, 124, 58), (112, 150, 70), (139, 115, 78), (140, 140, 140), (238, 238, 238)),
    "desert": ((174, 130, 72), (198, 158, 91), (218, 190, 128), (180, 151, 112), (238, 221, 176)),
    "alpine": ((48, 82, 69), (91, 119, 91), (119, 119, 112), (175, 184, 190), (245, 248, 250)),
    "volcanic": ((49, 49, 53), (78, 68, 63), (107, 76, 63), (145, 74, 48), (205, 132, 65)),
    "tropical": ((28, 105, 62), (57, 139, 74), (126, 139, 71), (150, 118, 82), (224, 205, 151)),
}


@dataclass
class TerrainParams:
    width: float = 100.0  # volume extent along x
    height: float = 30.0  # volume extent along y (the terrain never goes above this)
    depth: float = 100.0  # volume extent along z
    polys: int = 200  # wedge: triangles, cuboid: cells (= cuboids)
    kind: str = WEDGE_KIND
    seed: int = 1
    roughness: float = 0.5  # 0 smooth hills .. 1 very rugged (amplitude kept by finer octaves)
    hill_size: float = 0.5  # wavelength of the biggest hills as a fraction of the longer horizontal side
    jitter: float = 0.25  # random sideways shift of interior vertices, as a fraction of a cell (wedge mode)
    floor: float = 0.15  # lowest point as a fraction of the volume height (0..1)
    thickness: float = 0.0  # slab thickness; 0 = automatic (30% of the smaller cell side)
    colour_mode: str = "height"
    colour: Tuple[int, int, int] = (74, 124, 58)
    centre: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # middle of the volume's BOTTOM face
    high_side: str = "+z"  # the game's wedge convention (config.wedge.high_side)
    landform: str = "rolling"
    biome: str = "temperate"
    max_parts: int = MAX_PARTS

    def validate(self) -> None:
        for name in ("width", "height", "depth"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and np.isfinite(v) and v > 0):
                raise ValidationError(f"terrain {name} must be greater than zero")
        if self.kind not in KINDS:
            raise ValidationError(f"kind must be one of {KINDS}")
        if int(self.polys) != self.polys or self.polys < (2 if self.kind == WEDGE_KIND else 1):
            raise ValidationError("polygon count must be a whole number (at least 2 triangles or 1 cuboid)")
        if not 0.0 <= self.roughness <= 1.0:
            raise ValidationError("roughness must be between 0 and 1")
        if not 0.02 <= self.hill_size <= 2.0:
            raise ValidationError("hill size must be between 0.02 and 2 (fraction of the longer side)")
        if not 0.0 <= self.jitter <= MAX_JITTER:
            raise ValidationError(f"jitter must be between 0 and {MAX_JITTER}")
        if not 0.0 <= self.floor < 1.0:
            raise ValidationError("floor must be from 0 up to (not including) 1")
        if self.thickness < 0:
            raise ValidationError("thickness cannot be negative")
        if self.colour_mode not in COLOUR_MODES:
            raise ValidationError(f"colour mode must be one of {COLOUR_MODES}")
        if self.landform not in LANDFORMS:
            raise ValidationError(f"landform must be one of {LANDFORMS}")
        if self.biome not in BIOME_PALETTES:
            raise ValidationError(f"biome must be one of {tuple(BIOME_PALETTES)}")
        if len(self.colour) != 3 or any(not 0 <= int(c) <= 255 for c in self.colour):
            raise ValidationError("colour must be three numbers from 0 to 255")
        if len(self.centre) != 3:
            raise ValidationError("terrain origin needs three numbers")


@dataclass
class TerrainResult:
    wedges: List[dict] = field(default_factory=list)  # Shape kwargs: size, position, orientation, color
    cuboids: List[dict] = field(default_factory=list)
    nx: int = 0
    nz: int = 0
    margin: float = 0.0  # how far the outline was pulled in from the volume on every side
    thickness: float = 0.0
    polys: int = 0  # what was really made (may differ slightly from the request)
    vertices: Optional[np.ndarray] = None  # (nx+1, nz+1, 3) surface points, world space
    triangles: Optional[np.ndarray] = None  # (T,3,3) wedge mode: the surface triangles, normals up
    notes: List[str] = field(default_factory=list)

    @property
    def parts(self) -> int:
        return len(self.wedges) + len(self.cuboids)

    @property
    def commands(self) -> int:
        return self.parts * 4  # create, size, color, move


# --------------------------------------------------------------------------- sizing
def grid_for_polys(width: float, depth: float, polys: int, kind: str) -> Tuple[int, int, int]:
    """(cells along x, cells along z, polygons actually made) for the requested polygon count.

    The cells are kept close to square so triangles / slabs are not slivers.  wedge: 2 triangles a cell.
    """
    per_cell = 2 if kind == WEDGE_KIND else 1
    cells = max(1, int(round(polys / per_cell)))
    nz = max(1, int(round(np.sqrt(cells * depth / width))))
    nx = max(1, int(round(cells / nz)))
    return nx, nz, nx * nz * per_cell


def max_polys(kind: str) -> int:
    return MAX_PARTS // 2 if kind == WEDGE_KIND else MAX_PARTS


def estimate_parts(params: TerrainParams) -> Tuple[int, int, int, int]:
    """(cells x, cells z, polygons, parts at most) without generating anything."""
    nx, nz, polys = grid_for_polys(params.width, params.depth, params.polys, params.kind)
    return nx, nz, polys, polys * 2 if params.kind == WEDGE_KIND else polys


# --------------------------------------------------------------------------- noise
def _smooth(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def _value_noise(rng: np.random.Generator, x: np.ndarray, z: np.ndarray, spacing: float, extent_x: float, extent_z: float):
    """Smooth random values in [0,1] at world points (x,z) from a random lattice of the given spacing."""
    lx = int(np.ceil(extent_x / spacing)) + 3
    lz = int(np.ceil(extent_z / spacing)) + 3
    lattice = rng.random((lx, lz))
    fx, fz = x / spacing, z / spacing
    ix, iz = np.floor(fx).astype(int), np.floor(fz).astype(int)
    tx, tz = _smooth(fx - ix), _smooth(fz - iz)
    a, b = lattice[ix, iz], lattice[ix + 1, iz]
    c, d = lattice[ix, iz + 1], lattice[ix + 1, iz + 1]
    return (a * (1 - tx) + b * tx) * (1 - tz) + (c * (1 - tx) + d * tx) * tz


def height_noise(x: np.ndarray, z: np.ndarray, width: float, depth: float, seed: int, roughness: float, hill_size: float):
    """Fractal noise at the (x, z) points (given from 0..width / 0..depth), unnormalised, deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    wavelength = max(width, depth) * hill_size
    persistence = 0.35 + 0.4 * roughness  # rough terrain keeps more of its fine octaves
    total, amp = np.zeros_like(x, dtype=float), 1.0
    for octave in range(OCTAVES):
        spacing = max(wavelength / (2 ** octave), 1e-9)
        total += amp * _value_noise(rng, x, z, spacing, width, depth)
        amp *= persistence
    return total


# --------------------------------------------------------------------------- surface
def build_surface(params: TerrainParams, nx: int, nz: int, margin: float = 0.0, floor_y: Optional[float] = None) -> np.ndarray:
    """Surface vertices (nx+1, nz+1, 3) in world space; edge vertices stay on the (inset) outline.

    ``margin`` pulls the outline in from the volume on every side, ``floor_y`` is the lowest height above the
    volume's bottom (default: params.floor of the volume height).
    """
    width, depth = params.width - 2 * margin, params.depth - 2 * margin
    floor_y = params.floor * params.height if floor_y is None else floor_y
    rng = np.random.default_rng(params.seed + 7919)
    xs = np.linspace(0.0, width, nx + 1)
    zs = np.linspace(0.0, depth, nz + 1)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    jitter = params.jitter if params.kind == WEDGE_KIND else 0.0  # slabs need a regular grid
    if jitter > 0 and nx > 1 and nz > 1:
        cw, cd = width / nx, depth / nz
        jx = (rng.random(gx.shape) * 2 - 1) * jitter * cw
        jz = (rng.random(gz.shape) * 2 - 1) * jitter * cd
        jx[[0, -1], :] = 0.0
        jx[:, [0, -1]] = 0.0
        jz[[0, -1], :] = 0.0
        jz[:, [0, -1]] = 0.0
        gx, gz = gx + jx, gz + jz
    n = height_noise(gx, gz, width, depth, params.seed, params.roughness, params.hill_size)
    span = float(n.max() - n.min())
    n = (n - n.min()) / span if span > 1e-12 else np.full_like(n, 0.5)
    # Landform profiles reshape the same deterministic noise without changing its seed.
    if params.landform == "mountains":
        n = np.power(n, 1.55)  # narrower peaks and broader lower slopes
    elif params.landform == "plateau":
        t = np.clip((n - 0.38) / 0.24, 0.0, 1.0)
        n = t * t * (3.0 - 2.0 * t)  # flatter lowlands and broad raised plateaus
    elif params.landform == "island":
        rx = (gx - width / 2.0) / max(width / 2.0, 1e-9)
        rz = (gz - depth / 2.0) / max(depth / 2.0, 1e-9)
        radial = np.sqrt(rx * rx + rz * rz)
        edge = np.clip((1.0 - radial) * 1.7, 0.0, 1.0)
        edge = edge * edge * (3.0 - 2.0 * edge)
        n *= edge  # terrain falls toward the perimeter
    y = floor_y + (params.height - floor_y) * n
    cx, cy, cz = params.centre
    return np.stack([gx - width / 2.0 + cx, y + cy, gz - depth / 2.0 + cz], axis=-1)


def _colour_at(params: TerrainParams, level: float, floor_frac: float) -> Tuple[int, int, int]:
    """Colour for a surface patch at ``level`` (fraction of the volume height; ``floor_frac`` = the lowest point)."""
    if params.colour_mode == "single":
        return tuple(int(c) for c in params.colour)
    palette = BIOME_PALETTES[params.biome]
    t = float(np.clip((level - floor_frac) / max(1.0 - floor_frac, 1e-9), 0.0, 1.0)) * (len(palette) - 1)
    i = min(int(t), len(palette) - 2)
    f = t - i
    return tuple(int(round(palette[i][k] * (1 - f) + palette[i + 1][k] * f)) for k in range(3))


def _up_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The triangle ordered so its normal points up (+y); None if it is degenerate in plan view."""
    nrm = np.cross(b - a, c - a)
    if abs(nrm[1]) < 1e-12:
        return None
    return (a, b, c) if nrm[1] > 0 else (a, c, b)


def surface_triangles(verts: np.ndarray, seed: int) -> np.ndarray:
    """Two triangles a cell, normals up; the diagonal direction is chosen at random for a natural look."""
    rng = np.random.default_rng(seed + 104729)
    nx, nz = verts.shape[0] - 1, verts.shape[1] - 1
    flip = rng.random((nx, nz)) < 0.5
    out = []
    for i in range(nx):
        for j in range(nz):
            p00, p10, p01, p11 = verts[i, j], verts[i + 1, j], verts[i, j + 1], verts[i + 1, j + 1]
            options = (
                ((p00, p01, p10), (p11, p10, p01)),  # diagonal p10-p01
                ((p00, p01, p11), (p00, p11, p10)),  # diagonal p00-p11
            )
            order = (1, 0) if flip[i, j] else (0, 1)
            for choice in order:
                tris = [_up_triangle(*t) for t in options[choice]]
                if all(t is not None for t in tris):
                    out.extend(tris)
                    break
            else:
                raise ValidationError("terrain folded over itself; lower the jitter")
    return np.array(out, dtype=float)


# --------------------------------------------------------------------------- parts
def _wedge_parts(params: TerrainParams, tris: np.ndarray, thickness: float, floor_frac: float, result: TerrainResult) -> None:
    result.triangles = tris
    for a, b, c in tris:
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        shift = -n * thickness / 2.0  # sink the slab behind the surface: its top face is the surface
        level = ((a[1] + b[1] + c[1]) / 3.0 - params.centre[1]) / params.height
        colour = _colour_at(params, level, floor_frac)
        for w in triangle_to_wedges(a + shift, b + shift, c + shift, thickness, params.high_side):
            result.wedges.append(dict(size=w.size, position=w.position, orientation=w.orientation, color=colour))


def _plane_frame(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(unit up-normal, orthonormal right-handed frame [ex, n, ez]) of the best-fit plane through the corners."""
    centred = corners - corners.mean(axis=0)
    n = np.linalg.svd(centred)[2][-1]
    if n[1] < 0:
        n = -n
    ex = np.array([1.0, 0.0, 0.0]) - n[0] * n
    ex /= np.linalg.norm(ex)
    ez = np.cross(ex, n)
    return n, np.column_stack([ex, n, ez])


def _cell_slabs(verts: np.ndarray, thickness: float):
    """For every grid cell: (size, centre, frame, centroid) of the tilted slab that covers it."""
    nx, nz = verts.shape[0] - 1, verts.shape[1] - 1
    for i in range(nx):
        for j in range(nz):
            corners = np.array([verts[i, j], verts[i + 1, j], verts[i + 1, j + 1], verts[i, j + 1]])
            n, frame = _plane_frame(corners)
            centroid = corners.mean(axis=0)
            local = (corners - centroid) @ frame  # columns: along ex, along n, along ez
            sx = float(local[:, 0].max() - local[:, 0].min()) * 1.04  # a little extra so neighbours overlap
            sz = float(local[:, 2].max() - local[:, 2].min()) * 1.04
            yield (sx, thickness, sz), centroid - n * thickness / 2.0, frame, centroid


def _cuboid_parts(params: TerrainParams, verts: np.ndarray, thickness: float, floor_frac: float, result: TerrainResult) -> None:
    for size, centre, frame, centroid in _cell_slabs(verts, thickness):
        level = (centroid[1] - params.centre[1]) / params.height
        result.cuboids.append(
            dict(size=size, position=tuple(float(v) for v in centre), orientation=frame,
                 color=_colour_at(params, level, floor_frac))
        )


def _overhang(params: TerrainParams, verts: np.ndarray, thickness: float, tris: Optional[np.ndarray]) -> float:
    """How far any part would stick out sideways beyond the volume (0 = all inside)."""
    cx, _, cz = params.centre
    lo = np.array([cx - params.width / 2.0, cz - params.depth / 2.0])
    hi = np.array([cx + params.width / 2.0, cz + params.depth / 2.0])
    if tris is not None:  # wedges: the sunk prism under each triangle
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        pts = np.concatenate([tris.reshape(-1, 3), (tris - n[:, None, :] * thickness).reshape(-1, 3)])
    else:  # cuboids: the 8 corners of every slab
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        pts = np.concatenate([c + (signs * np.array(size) / 2.0) @ f.T for size, c, f, _ in _cell_slabs(verts, thickness)])
    xz = pts[:, [0, 2]]
    return float(max(0.0, (lo - xz.min(axis=0)).max(), (xz.max(axis=0) - hi).max()))


def generate_terrain(params: TerrainParams, progress: Optional[Callable[[float], None]] = None) -> TerrainResult:
    """Build the terrain; raises ValidationError for bad inputs or when it would exceed the part cap."""
    params.validate()
    tick = progress or (lambda f: None)
    nx, nz, polys, upper = estimate_parts(params)
    if upper > params.max_parts:
        raise ValidationError(
            f"{polys} polygons would need up to {upper} parts, over the cap of {params.max_parts}. Lower the polygon count."
        )
    cell = min(params.width / nx, params.depth / nz)
    thickness = params.thickness if params.thickness > 0 else max(0.3 * cell, 1e-3)
    result = TerrainResult(nx=nx, nz=nz, polys=polys, thickness=thickness)
    if polys != params.polys:
        result.notes.append(f"Grid {nx} x {nz} cells gives {polys} polygons (you asked for {params.polys}).")
    # the lowest body point is floor_y - thickness, so lift the floor to keep everything above the volume's bottom
    floor_y = max(params.floor * params.height, thickness)
    if floor_y >= params.height:
        raise ValidationError(
            f"The volume is only {params.height:g} high but each slab is {thickness:g} thick. "
            "Make the volume taller, lower the polygon count's thickness, or set a smaller thickness."
        )
    if floor_y > params.floor * params.height + 1e-9:
        result.notes.append(f"Lowest point raised to {floor_y:g} so the slabs stay inside the volume.")
    floor_frac = floor_y / params.height
    tick(0.1)
    margin, tris, verts = 0.0, None, None
    for _ in range(10):  # pull the outline in until no sunk slab leans out of the volume
        if min(params.width, params.depth) - 2 * margin < 2 * cell * 0.25:
            raise ValidationError("The volume is too small for this slab thickness; lower the thickness or polygon count.")
        verts = build_surface(params, nx, nz, margin, floor_y)
        tris = surface_triangles(verts, params.seed) if params.kind == WEDGE_KIND else None
        over = _overhang(params, verts, thickness, tris)
        if over <= 1e-9:
            break
        margin += over * 1.02 + 1e-9
    else:
        raise ValidationError("Could not fit the terrain inside the volume; lower the thickness.")
    if margin > 0:
        result.notes.append(f"Outline pulled in {margin:.3g} from each side so the sloped slabs stay inside the volume.")
    result.margin, result.vertices = margin, verts
    tick(0.5)
    if params.kind == WEDGE_KIND:
        _wedge_parts(params, tris, thickness, floor_frac, result)
    else:
        _cuboid_parts(params, verts, thickness, floor_frac, result)
    if params.kind == CUBOID_KIND and params.jitter > 0:
        result.notes.append("Jitter is ignored for cuboids (they need a regular grid).")
    tick(1.0)
    return result


def _numbers(text: str, count: int, name: str) -> Tuple[float, ...]:
    """``count`` numbers separated by commas, spaces or semicolons ("1, 2, 3" or "1 2 3")."""
    parts = [p for p in re.split(r"[,\s;]+", str(text).strip()) if p]
    if len(parts) != count:
        raise ValidationError(f"{name}: expected {count} numbers, got {len(parts)}")
    return tuple(parse_float(p, name) for p in parts)


def parse_inputs(
    width, height, depth, polys, kind, seed, roughness, hill_size, jitter, floor_pct, thickness,
    colour_mode, colour_text, centre_text, high_side="+z", landform="rolling", biome="temperate",
) -> TerrainParams:
    """Turn the text typed in the tab into validated TerrainParams (floor_pct and hill_size in percent)."""
    colour = tuple(int(round(v)) for v in _numbers(colour_text, 3, "colour"))
    params = TerrainParams(
        width=parse_float(width, "width"),
        height=parse_float(height, "height"),
        depth=parse_float(depth, "depth"),
        polys=int(round(parse_float(polys, "polygons"))),
        kind=kind,
        seed=int(round(parse_float(seed, "seed"))),
        roughness=parse_float(roughness, "roughness") / 100.0,
        hill_size=parse_float(hill_size, "hill size") / 100.0,
        jitter=parse_float(jitter, "jitter") / 100.0,
        floor=parse_float(floor_pct, "lowest point") / 100.0,
        thickness=parse_float(thickness, "thickness"),
        colour_mode=colour_mode,
        colour=colour,
        centre=tuple(_numbers(centre_text, 3, "centre")),
        high_side=high_side,
        landform=landform,
        biome=biome,
    )
    params.validate()
    return params
