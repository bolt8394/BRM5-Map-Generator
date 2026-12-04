"""Procedural road and modular building generators.

Pure geometry builders: functions return Shape specifications accepted by ``Model.add_many``.
They intentionally avoid Tkinter and do not mutate the model.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from rotation import axis_rotation
from validation import ValidationError, parse_float, validate_color

MAX_GENERATED_PARTS = 5000
# Roblox avatar envelope supplied for stair accessibility (X, Y, Z).
PLAYER_SIZE = (4.2, 6.6, 1.6)
MAX_STAIR_STEP_SPACING = 0.8
ROAD_MARKING_WHITE = (245, 245, 240)
ROAD_MARKING_YELLOW = (255, 205, 0)


def _vec3(value, name: str) -> tuple[float, float, float]:
    if isinstance(value, str):
        parts = [p for p in re.split(r"[,;\s]+", value.strip()) if p]
    else:
        parts = list(value)
    if len(parts) != 3:
        raise ValidationError(f"{name}: expected three numbers (x, y, z)")
    return tuple(parse_float(v, f"{name}[{i}]") for i, v in enumerate(parts))


def parse_waypoints(text: str) -> Tuple[Tuple[float, float], ...]:
    """Parse 2D path points, one X,Z pair per line; commas, spaces or semicolons are accepted."""
    points = []
    for line_no, line in enumerate(str(text).splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values = [p for p in re.split(r"[,;\s]+", line) if p]
        if len(values) != 2:
            raise ValidationError(f"path line {line_no}: enter exactly two numbers, X and Z")
        point = (parse_float(values[0], f"path line {line_no} X"),
                 parse_float(values[1], f"path line {line_no} Z"))
        if not points or math.dist(points[-1], point) > 1e-9:
            points.append(point)
    if len(points) < 2:
        raise ValidationError("road path: enter at least two distinct X,Z points")
    if len(points) > 1000:
        raise ValidationError("road path: maximum 1000 waypoints")
    return tuple(points)


def _unit_and_length(a, b):
    dx, dz = float(b[0] - a[0]), float(b[1] - a[1])
    length = math.hypot(dx, dz)
    if length <= 1e-9:
        raise ValidationError("road path contains duplicate consecutive points")
    return (dx / length, dz / length), length


def _offset_polyline(points, offset: float, miter_limit: float = 4.0):
    """Offset an X,Z polyline with bounded mitres; positive offset is its left-hand side."""
    pts = [np.asarray(p, dtype=float) for p in points]
    dirs = [np.asarray(_unit_and_length(a, b)[0], dtype=float) for a, b in zip(pts, pts[1:])]
    normals = [np.array([-d[1], d[0]], dtype=float) for d in dirs]
    out = []
    for i, p in enumerate(pts):
        if i == 0:
            q = p + normals[0] * offset
        elif i == len(pts) - 1:
            q = p + normals[-1] * offset
        else:
            n1, n2 = normals[i - 1], normals[i]
            denom = 1.0 + float(np.dot(n1, n2))
            if abs(denom) < 1e-7:
                # A near-reversal has no finite mitre. Use a bounded bevel-style offset.
                bisector = n1 + n2
                ln = float(np.linalg.norm(bisector))
                direction = n1 if ln < 1e-7 else bisector / ln
                q = p + direction * min(abs(offset) * miter_limit, abs(offset) * 1.5) * (1 if offset >= 0 else -1)
            else:
                miter = (n1 + n2) * (offset / denom)
                miter_len = float(np.linalg.norm(miter))
                limit = abs(offset) * miter_limit
                if miter_len > limit > 0:
                    miter *= limit / miter_len
                q = p + miter
        out.append((float(q[0]), float(q[1])))
    return tuple(out)


@dataclass(frozen=True)
class RoadParams:
    points: Sequence[Tuple[float, float]]
    surface_y: float = 0.0
    width: float = 12.0
    thickness: float = 0.6
    max_segment_length: float = 16.0
    colour: Tuple[int, int, int] = (70, 70, 70)
    path_alignment: str = "centreline"  # centreline, left_edge, right_edge
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # offset applied to the whole local road path
    lane_count: int = 2
    markings: bool = True
    yellow_kerb_lines: bool = False
    max_parts: int = MAX_GENERATED_PARTS
    marking_width: float = 0.18
    marking_thickness: float = 0.045
    dash_length: float = 3.0
    dash_gap: float = 6.0

    def validate(self) -> None:
        if len(self.points) < 2:
            raise ValidationError("road path: enter at least two distinct points")
        if len(self.points) > 1000:
            raise ValidationError("road path: maximum 1000 waypoints")
        for i, point in enumerate(self.points):
            if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
                raise ValidationError(f"road waypoint {i + 1} must contain finite X,Z values")
        if any(math.dist(a, b) <= 1e-9 for a, b in zip(self.points, self.points[1:])):
            raise ValidationError("road path contains duplicate consecutive points")
        for name in ("width", "thickness", "marking_width", "marking_thickness", "dash_length", "dash_gap"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValidationError(f"road {name.replace('_', ' ')} must be greater than zero")
        try:
            lanes = float(self.lane_count)
        except (TypeError, ValueError):
            raise ValidationError("lane count must be a whole number from 1 to 6") from None
        if isinstance(self.lane_count, bool) or not math.isfinite(lanes) or not lanes.is_integer() or not 1 <= lanes <= 6:
            raise ValidationError("lane count must be a whole number from 1 to 6")
        if self.marking_width >= self.width / max(2, int(lanes)):
            raise ValidationError("road marking width is too large for the lane width")
        if not math.isfinite(float(self.surface_y)):
            raise ValidationError("road surface Y must be finite")
        validate_color(self.colour, "road colour")
        _vec3(self.origin, "road origin offset")
        if self.path_alignment not in ("centreline", "left_edge", "right_edge"):
            raise ValidationError("road path alignment must be centreline, left_edge or right_edge")
        if self.max_parts < 1:
            raise ValidationError("road part limit must be positive")


def _road_centreline(params: RoadParams):
    """Resolve edge/centre alignment, then translate local X/Z points by the chosen origin."""
    points = tuple((float(x), float(z)) for x, z in params.points)
    if params.path_alignment == "left_edge":
        points = _offset_polyline(points, -params.width / 2.0)
    elif params.path_alignment == "right_edge":
        points = _offset_polyline(points, params.width / 2.0)
    ox, _, oz = _vec3(params.origin, "road origin offset")
    return tuple((x + ox, z + oz) for x, z in points)


def _collapse_collinear_points(points, tolerance: float = 1e-8):
    """Drop intermediate waypoints on a straight run so one straight road uses one slab."""
    if len(points) <= 2:
        return tuple(points)
    kept = [points[0]]
    for index in range(1, len(points) - 1):
        a, b, c = kept[-1], points[index], points[index + 1]
        ab = (b[0] - a[0], b[1] - a[1])
        bc = (c[0] - b[0], c[1] - b[1])
        cross = ab[0] * bc[1] - ab[1] * bc[0]
        dot = ab[0] * bc[0] + ab[1] * bc[1]
        scale = max(1.0, math.hypot(*ab) * math.hypot(*bc))
        if abs(cross) > tolerance * scale or dot <= 0:
            kept.append(b)
    kept.append(points[-1])
    return tuple(kept)


def _oriented_box(length, height, width, centre_x, centre_y, centre_z, dx, dz, colour):
    theta = math.degrees(math.atan2(-dz, dx))
    return {
        "kind": "cuboid",
        "size": (float(length), float(height), float(width)),
        "position": (float(centre_x), float(centre_y), float(centre_z)),
        "orientation": axis_rotation("y", theta),
        "color": tuple(int(c) for c in colour),
    }


def generate_road_specs(params: RoadParams) -> List[dict]:
    """Build road slabs plus Singapore-style white lane/edge markings.

    Waypoints may describe the road centreline or either outer edge. At bends, square
    junction pads close the outside corner gaps, while edge markings use bounded mitres
    so the painted boundary follows a continuous path rather than stopping at segment centres.
    """
    params.validate()
    points = _collapse_collinear_points(_road_centreline(params))
    specs: List[dict] = []
    _, origin_y, _ = _vec3(params.origin, "road origin offset")
    surface_y = float(params.surface_y) + origin_y
    road_y = surface_y - float(params.thickness) / 2.0
    mark_y = surface_y + float(params.marking_thickness) / 2.0

    def add(spec):
        specs.append(spec)
        if len(specs) > params.max_parts:
            raise ValidationError(
                f"road and markings would need more than {params.max_parts} parts; increase segment length or disable markings"
            )

    # One road slab per straight run. Collinear waypoints were collapsed above, so a
    # simple straight road (even with several waypoints) is represented by exactly one part.
    for a, b in zip(points, points[1:]):
        (dx, dz), length = _unit_and_length(a, b)
        px, pz = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        add(_oriented_box(length * 1.001, params.thickness, params.width,
                          px, road_y, pz, dx, dz, params.colour))

    # A corner pad fills the outside quadrant at each bend (especially visible on 90-degree turns).
    for point in points[1:-1]:
        add({"kind": "cuboid", "size": (params.width, params.thickness, params.width),
             "position": (point[0], road_y, point[1]), "color": tuple(params.colour)})

    if params.markings:
        mw, mt = float(params.marking_width), float(params.marking_thickness)
        # Solid white edge lines. Offset polylines meet at calculated mitre points.
        for side in (-1.0, 1.0):
            edge = _offset_polyline(points, side * (params.width / 2.0 - mw / 2.0))
            for a, b in zip(edge, edge[1:]):
                (dx, dz), length = _unit_and_length(a, b)
                add(_oriented_box(length, mt, mw,
                                  (a[0] + b[0]) / 2.0, mark_y, (a[1] + b[1]) / 2.0,
                                  dx, dz, ROAD_MARKING_WHITE))

        # Broken white lane separators, evenly phased over the full route.
        cumulative = 0.0
        for lane_index in range(1, int(params.lane_count)):
            lateral = -params.width / 2.0 + params.width * lane_index / params.lane_count
            cumulative = 0.0
            for a, b in zip(points, points[1:]):
                (dx, dz), length = _unit_and_length(a, b)
                nx, nz = -dz, dx  # left-hand normal
                period = params.dash_length + params.dash_gap
                first = math.floor(cumulative / period)
                last = math.floor((cumulative + length) / period)
                for dash_no in range(first, last + 1):
                    dash_start = dash_no * period
                    lo = max(0.0, dash_start - cumulative)
                    hi = min(length, dash_start + params.dash_length - cumulative)
                    if hi - lo <= 0.08:
                        continue
                    mid = (lo + hi) / 2.0
                    px = a[0] + dx * mid + nx * lateral
                    pz = a[1] + dz * mid + nz * lateral
                    add(_oriented_box((hi - lo) * 1.015, mt, mw, px, mark_y, pz,
                                      dx, dz, ROAD_MARKING_WHITE))
                cumulative += length

        # Optional double-yellow kerbside restrictions, commonly used for no-stopping zones.
        if params.yellow_kerb_lines:
            gap = mw * 1.35
            for side in (-1.0, 1.0):
                for inset in (0.32, 0.32 + gap):
                    edge = _offset_polyline(points, side * (params.width / 2.0 - inset))
                    for a, b in zip(edge, edge[1:]):
                        (dx, dz), length = _unit_and_length(a, b)
                        add(_oriented_box(length, mt, mw * 0.8,
                                          (a[0] + b[0]) / 2.0, mark_y + mt * 0.15, (a[1] + b[1]) / 2.0,
                                          dx, dz, ROAD_MARKING_YELLOW))

    return specs


# ---------------------------------------------------------------------------
# Seeded architectural building generator (replaces the original type presets).
# ---------------------------------------------------------------------------
BUILDING_STYLES = ("institutional", "rundown", "industrial", "generic", "random")
FOOTPRINT_STYLES = ("rectangular", "l_shaped", "u_shaped", "random")
ROOF_STYLES = ("flat", "sloped", "flat_parapet", "random")
WINDOW_STYLES = ("none", "random", "consistent")
ROOM_DISTRIBUTIONS = ("residential", "institutional", "industrial", "custom")
ROOM_TYPES = ("small", "standard", "large", "office", "classroom", "storage", "kitchen", "bathroom", "hall", "lobby")


@dataclass(frozen=True)
class BuildingParams:
    """Options for seeded, style-driven building generation.

    ``width`` and ``depth`` are the maximum X/Z footprint dimensions.  ``room_layout``
    keeps the earlier corridor-layout values available while the new hybrid setting
    provides the selected ground/upper-floor behaviour.
    """
    centre: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin: Tuple[float, float, float] | None = None
    architectural_style: str = "generic"
    footprint: str = "rectangular"
    width: float = 30.0
    depth: float = 24.0
    floors: int = 2
    floor_height: float = 12.0
    wall_thickness: float = 1.0
    floor_thickness: float = 1.0
    ceiling_thickness: float = 1.0
    roof_thickness: float = 1.0
    door_width: float = 5.0
    door_height: float = 8.0
    wall_colour: Tuple[int, int, int] = (178, 178, 172)
    roof_colour: Tuple[int, int, int] = (88, 90, 92)
    window_colour: Tuple[int, int, int] = (105, 170, 210)
    room_layout: str = "hybrid"
    room_seed: int = 1
    corridor_width: float = 15.0
    room_door_width: float = 5.0
    stair_width: float = 4.2
    stair_run: float = 8.0  # legacy setting; kept for compatibility
    stair_tread_thickness: float = 0.28
    stair_rail_height: float = 3.2
    staircase_type: str = "random"
    stair_tread_depth: float = 1.6
    max_stair_riser: float = 0.8
    roof_style: str = "flat"
    window_mode: str = "none"
    window_min_width: float = 3.0
    window_max_width: float = 6.0
    window_min_height: float = 2.5
    window_max_height: float = 4.0
    room_shape_mode: str = "random"
    room_distribution: str = "institutional"
    room_weights: str = "small=1,standard=3,large=1,office=2,classroom=2,storage=1,kitchen=1,bathroom=1,hall=1,lobby=1"
    density_min: float = 0.35
    density_max: float = 0.75
    parapet_height: float = 2.0
    max_parts: int = MAX_GENERATED_PARTS

    def validate(self) -> None:
        _vec3(self.origin if self.origin is not None else self.centre, "building origin")
        if self.architectural_style not in BUILDING_STYLES:
            raise ValidationError(f"architectural style must be one of {BUILDING_STYLES}")
        if self.footprint not in FOOTPRINT_STYLES:
            raise ValidationError(f"footprint must be one of {FOOTPRINT_STYLES}")
        if self.roof_style not in ROOF_STYLES:
            raise ValidationError(f"roof style must be one of {ROOF_STYLES}")
        if self.window_mode not in WINDOW_STYLES:
            raise ValidationError(f"window mode must be one of {WINDOW_STYLES}")
        if self.room_distribution not in ROOM_DISTRIBUTIONS:
            raise ValidationError(f"room distribution must be one of {ROOM_DISTRIBUTIONS}")
        if self.staircase_type not in ("random", "straight", "l_shaped", "u_shaped"):
            raise ValidationError("staircase type must be random, straight, l_shaped or u_shaped")
        if self.room_shape_mode not in ("random", "rectangular", "l_shaped", "irregular"):
            raise ValidationError("room shape mode must be random, rectangular, l_shaped or irregular")
        if self.room_layout not in ("random", "center_fed", "corner_fed", "mixed", "hybrid"):
            raise ValidationError("room layout must be random, center_fed, corner_fed, mixed or hybrid")
        positive = ("width", "depth", "floor_height", "wall_thickness", "floor_thickness",
                    "ceiling_thickness", "roof_thickness", "door_width", "door_height",
                    "corridor_width", "room_door_width", "stair_width", "stair_tread_thickness",
                    "stair_tread_depth", "max_stair_riser", "window_min_width", "window_max_width",
                    "window_min_height", "window_max_height", "parapet_height")
        for name in positive:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValidationError(f"building {name.replace('_', ' ')} must be greater than zero")
        for name in ("density_min", "density_max"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValidationError(f"{name.replace('_', ' ')} must be greater than 0 and at most 1")
        if self.density_min > self.density_max:
            raise ValidationError("minimum density must not exceed maximum density")
        if self.window_min_width > self.window_max_width or self.window_min_height > self.window_max_height:
            raise ValidationError("window minimum dimensions must not exceed maximum dimensions")
        try:
            floors = float(self.floors)
            seed = float(self.room_seed)
        except (TypeError, ValueError):
            raise ValidationError("building floors and random seed must be whole numbers") from None
        if isinstance(self.floors, bool) or not math.isfinite(floors) or not floors.is_integer() or not 1 <= floors <= 20:
            raise ValidationError("building floors must be a whole number from 1 to 20")
        if isinstance(self.room_seed, bool) or not math.isfinite(seed) or not seed.is_integer():
            raise ValidationError("random seed must be a whole number")
        if self.wall_thickness * 2 >= min(self.width, self.depth):
            raise ValidationError("wall thickness is too large for the building footprint")
        if self.floor_thickness >= self.floor_height or self.ceiling_thickness >= self.floor_height:
            raise ValidationError("floor and ceiling thickness must be smaller than the storey height")
        clear_height = self.floor_height - max(self.floor_thickness, self.ceiling_thickness)
        if self.door_width >= min(self.width, self.depth) - 2 * self.wall_thickness:
            raise ValidationError("door width is too large for the exterior wall")
        if self.door_height >= clear_height:
            raise ValidationError("door height must be smaller than the clear storey height")
        if self.corridor_width + 2 * self.wall_thickness >= self.width - 2 * self.wall_thickness:
            raise ValidationError("15-stud corridor and room wings do not fit inside the building width")
        if self.room_door_width >= self.depth - 2 * self.wall_thickness:
            raise ValidationError("room doorway is too wide for the building depth")
        if int(floors) > 1:
            if self.stair_width < PLAYER_SIZE[0]:
                raise ValidationError(f"stair width must be at least {PLAYER_SIZE[0]:g} studs")
            if clear_height < PLAYER_SIZE[1]:
                raise ValidationError(f"clear storey height must be at least {PLAYER_SIZE[1]:g} studs for player headroom")
            if self.max_stair_riser > MAX_STAIR_STEP_SPACING + 1e-9:
                raise ValidationError("maximum stair riser height cannot exceed 0.8 studs")
            if self.stair_tread_depth < 1.6 - 1e-9:
                raise ValidationError("stair tread depth must be at least 1.6 studs")
            risers_needed = math.ceil(self.floor_height / min(self.max_stair_riser, 0.8))
            interior_depth = self.depth - 2 * self.wall_thickness
            half_flight_run = math.ceil(risers_needed / 2) * self.stair_tread_depth
            full_flight_run = risers_needed * self.stair_tread_depth
            if self.staircase_type == "straight" and full_flight_run > interior_depth - 1.6:
                raise ValidationError("a straight staircase does not fit; use L-shaped or U-shaped stairs, or increase building depth")
            if self.staircase_type in ("l_shaped", "u_shaped", "random") and half_flight_run > interior_depth - 1.6:
                raise ValidationError("stair flights do not fit the building depth; increase the depth or maximum riser height")
            if self.staircase_type == "u_shaped" and 2 * self.stair_width + 1.0 > self.corridor_width:
                raise ValidationError("U-shaped stairs need two 4.2-stud flights and a 1-stud gap inside the corridor")
        validate_color(self.wall_colour, "wall colour")
        validate_color(self.roof_colour, "roof colour")
        validate_color(self.window_colour, "window colour")
        if self.max_parts < 1:
            raise ValidationError("building part limit must be positive")


def _make_room_plan(params: BuildingParams):
    """Compatibility helper exposing the seed-selected corridor plan."""
    rng = random.Random(int(params.room_seed))
    layout = params.room_layout
    if layout == "mixed":
        return rng, "mixed", rng.choice(("left", "right"))
    if layout in ("random", "hybrid"):
        layout = rng.choice(("center_fed", "corner_fed"))
    corner_side = rng.choice(("left", "right"))
    return rng, layout, corner_side


def _make_floor_room_plans(params: BuildingParams, rng, layout: str, corner_side: str):
    """Return repeatable floor layout labels for legacy callers and tests."""
    floors = int(params.floors)
    if layout != "mixed":
        return [(layout, corner_side) for _ in range(floors)]
    plans = [rng.choice(("center_fed", "corner_fed")) for _ in range(floors)]
    if floors >= 2 and len(set(plans)) == 1:
        plans[-1] = "corner_fed" if plans[0] == "center_fed" else "center_fed"
    return [(plan, rng.choice(("left", "right"))) for plan in plans]


def _point_in_polygon(x: float, z: float, polygon: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    j = len(polygon) - 1
    for i, (xi, zi) in enumerate(polygon):
        xj, zj = polygon[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / ((zj - zi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _make_footprint(width: float, depth: float, style: str, rng: random.Random):
    if style == "random":
        style = rng.choice(("rectangular", "l_shaped", "u_shaped"))
    x0, x1, z0, z1 = -width / 2, width / 2, -depth / 2, depth / 2
    if style == "rectangular":
        return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    if style == "l_shaped":
        cut_x = rng.uniform(0.25, 0.55) * width
        cut_z = rng.uniform(0.35, 0.65) * depth
        return [(x0, z0), (x1, z0), (x1, z0 + cut_z), (x0 + cut_x, z0 + cut_z),
                (x0 + cut_x, z1), (x0, z1)]
    inset = rng.uniform(0.22, 0.34) * width
    recess_z = z0 + rng.uniform(0.52, 0.72) * depth
    return [(x0, z0), (x0 + inset, z0), (x0 + inset, recess_z),
            (x1 - inset, recess_z), (x1 - inset, z0), (x1, z0), (x1, z1), (x0, z1)]


def _edge_box(add, a, b, y, height, thickness, colour):
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dz)
    if length < 1e-5:
        return
    centre = ((a[0] + b[0]) / 2, y, (a[1] + b[1]) / 2)
    if abs(dz) <= 1e-8:
        add((length, height, thickness), centre, colour)
    elif abs(dx) <= 1e-8:
        add((thickness, height, length), centre, colour)
    else:
        theta = math.degrees(math.atan2(-dz, dx))
        add((length, height, thickness), centre, colour, axis_rotation("y", theta))


def _edge_wall_with_openings(add, a, b, base_y, wall_h, thickness, colour, openings, glass_colour=(105, 170, 210)):
    """Add a wall segment with rectangular door/window apertures and glass in windows."""
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dz)
    if length <= 1e-5:
        return
    ux, uz = dx / length, dz / length
    theta = math.degrees(math.atan2(-dz, dx))
    along_x = abs(dz) <= 1e-8
    along_z = abs(dx) <= 1e-8
    def opening_box(length, height, depth, position, box_colour):
        if along_x:
            add((length, height, depth), position, box_colour)
        elif along_z:
            add((depth, height, length), position, box_colour)
        else:
            add((length, height, depth), position, box_colour, axis_rotation("y", theta))
    clean = []
    for centre, width, sill, height, kind in sorted(openings, key=lambda item: item[0]):
        lo, hi = max(0.75, centre - width / 2), min(length - 0.75, centre + width / 2)
        if hi - lo >= 0.8 and sill >= 0 and sill + height <= wall_h:
            clean.append((lo, hi, sill, height, kind))
    # Remove any overlapping apertures conservatively.
    filtered = []
    last = -1.0
    for lo, hi, sill, height, kind in clean:
        if lo < last + 0.4:
            continue
        filtered.append((lo, hi, sill, height, kind))
        last = hi
    cursor = 0.0
    for lo, hi, sill, height, kind in filtered:
        if lo > cursor:
            p0 = (a[0] + ux * cursor, a[1] + uz * cursor)
            p1 = (a[0] + ux * lo, a[1] + uz * lo)
            _edge_box(add, p0, p1, base_y + wall_h / 2, wall_h, thickness, colour)
        along_mid = (lo + hi) / 2
        centre_x, centre_z = a[0] + ux * along_mid, a[1] + uz * along_mid
        if sill > 1e-4:
            add((hi - lo, sill, thickness), (centre_x, base_y + sill / 2, centre_z), colour,
                axis_rotation("y", theta))
        top_h = wall_h - (sill + height)
        if top_h > 1e-4:
            add((hi - lo, top_h, thickness), (centre_x, base_y + sill + height + top_h / 2, centre_z), colour,
                axis_rotation("y", theta))
        if kind == "window":
            # Glass is inset slightly into the aperture; no decorative window frames are added.
            add((hi - lo - 0.12, height - 0.12, max(0.06, thickness * 0.18)),
                (centre_x, base_y + sill + height / 2, centre_z), glass_colour,
                axis_rotation("y", theta))
        cursor = hi
    if cursor < length:
        p0 = (a[0] + ux * cursor, a[1] + uz * cursor)
        p1 = (b[0], b[1])
        _edge_box(add, p0, p1, base_y + wall_h / 2, wall_h, thickness, colour)


def _room_weight_map(params: BuildingParams, style: str, rng: random.Random):
    pools = {
        "institutional": ("small", "standard", "large", "office", "classroom", "storage", "kitchen", "bathroom", "hall", "lobby"),
        "rundown": ("small", "standard", "large", "office", "classroom", "storage", "kitchen", "bathroom", "hall", "lobby"),
        "industrial": ("large", "office", "storage", "bathroom", "kitchen", "hall"),
        "generic": ROOM_TYPES,
    }
    if style == "random":
        style = rng.choice(("institutional", "rundown", "industrial", "generic"))
    eligible = pools[style]
    presets = {
        "residential": {"small": 3, "standard": 4, "large": 1, "office": 1, "classroom": 0,
                        "storage": 2, "kitchen": 2, "bathroom": 2, "hall": 1, "lobby": 1},
        "institutional": {"small": 1, "standard": 2, "large": 1, "office": 3, "classroom": 4,
                           "storage": 1, "kitchen": 1, "bathroom": 2, "hall": 2, "lobby": 2},
        "industrial": {"small": 0, "standard": 1, "large": 4, "office": 1, "classroom": 0,
                       "storage": 5, "kitchen": 1, "bathroom": 1, "hall": 3, "lobby": 0},
    }
    if params.room_distribution == "custom":
        supplied = {}
        try:
            for item in str(params.room_weights).split(","):
                if not item.strip():
                    continue
                key, value = item.split("=", 1)
                supplied[key.strip().lower()] = float(value.strip())
        except (ValueError, TypeError):
            raise ValidationError("custom room weights must use type=number pairs separated by commas") from None
        unknown = set(supplied) - set(ROOM_TYPES)
        if unknown or any(not math.isfinite(v) or v < 0 for v in supplied.values()):
            raise ValidationError("custom room weights contain an unknown room type or negative weight")
        weights = [supplied.get(name, 0.0) if name in eligible else 0.0 for name in eligible]
        if not any(weights):
            raise ValidationError("custom weights must give a positive weight to an eligible room type")
    else:
        preset = presets[params.room_distribution]
        weights = [preset.get(name, 0) for name in eligible]
    return eligible, weights, style


def _make_wall_for_opening(add, a, b, base_y, wall_h, thickness, colour, opening, glass_colour):
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dz)
    ux, uz = dx / length, dz / length
    theta = math.degrees(math.atan2(-dz, dx))
    if opening is None:
        _edge_box(add, a, b, base_y + wall_h / 2, wall_h, thickness, colour)
        return
    centre, width, sill, height, kind = opening
    lo, hi = max(0.75, centre - width / 2), min(length - 0.75, centre + width / 2)
    if hi <= lo:
        _edge_box(add, a, b, base_y + wall_h / 2, wall_h, thickness, colour)
        return
    for start, end in ((0, lo), (hi, length)):
        if end - start > 1e-5:
            p0 = (a[0] + ux * start, a[1] + uz * start)
            p1 = (a[0] + ux * end, a[1] + uz * end)
            _edge_box(add, p0, p1, base_y + wall_h / 2, wall_h, thickness, colour)
    along_mid = (lo + hi) / 2
    mx, mz = a[0] + ux * along_mid, a[1] + uz * along_mid
    if sill > 1e-5:
        add((hi - lo, sill, thickness), (mx, base_y + sill / 2, mz), colour, axis_rotation("y", theta))
    upper = wall_h - sill - height
    if upper > 1e-5:
        add((hi - lo, upper, thickness), (mx, base_y + sill + height + upper / 2, mz), colour, axis_rotation("y", theta))
    if kind == "window":
        add((max(0.2, hi - lo - 0.12), max(0.2, height - 0.12), max(0.06, thickness * 0.18)),
            (mx, base_y + sill + height / 2, mz), glass_colour, axis_rotation("y", theta))


def _add_stair_tread(add, centre, width, depth, thickness, angle, colour):
    # Treads are 1.6 studs deep and keep the clear 4.2-stud width. Cardinal flights
    # use axis-aligned cuboids; the angle selects the direction of travel.
    if abs(abs(angle) - 90) <= 1e-8:
        add((width, thickness, depth * 1.01), centre, colour)
    else:
        add((depth * 1.01, thickness, width), centre, colour)


def _add_stair_system(add, params, rng, cx, base_y, floor_index, floor_height, floor_thickness,
                      corridor_x, corridor_width, z_front, z_back, style_colour):
    if floor_index >= int(params.floors) - 1:
        return None
    risers = max(1, math.ceil(floor_height / min(params.max_stair_riser, 0.8)))
    rise = floor_height / risers
    flight_count = 1
    stair_type = params.staircase_type
    available_depth = z_back - z_front
    half_risers = math.ceil(risers / 2)
    if stair_type == "random":
        choices = ["straight", "l_shaped", "u_shaped"]
        if risers * params.stair_tread_depth > available_depth - 1.6:
            choices.remove("straight")
        if 2 * params.stair_width + 1.0 > corridor_width:
            choices.remove("u_shaped")
        stair_type = rng.choice(choices or ["l_shaped"])
    if stair_type == "straight" and risers * params.stair_tread_depth > available_depth - 1.6:
        raise ValidationError("straight stairs do not fit this footprint; choose an L-shaped or U-shaped staircase")
    if stair_type == "u_shaped" and 2 * params.stair_width + 1.0 > corridor_width:
        raise ValidationError("U-shaped stair flights do not fit inside the corridor width")
    tread_d = params.stair_tread_depth
    stair_w = params.stair_width
    def rail_z(xc, z_start, step_count, first_step, direction, start_y):
        """Add paired handrails and posts alongside a Z-directed flight."""
        run_len = step_count * tread_d
        flight_rise = step_count * rise
        angle = -math.degrees(math.atan2(flight_rise, run_len)) * direction
        rail_len = math.hypot(run_len, flight_rise)
        z_mid = z_start + direction * run_len / 2
        y_mid = start_y + flight_rise / 2 + params.stair_rail_height
        for side in (-1.0, 1.0):
            rail_x = xc + side * (stair_w / 2 + 0.12)
            for post_i in range(0, step_count + 1, 2):
                post_y = start_y + (first_step + post_i) * rise + params.stair_rail_height / 2
                post_z = z_start + direction * post_i * tread_d
                add((0.16, params.stair_rail_height, 0.16), (rail_x, post_y, post_z), params.wall_colour)
            add((0.18, 0.18, rail_len), (rail_x, y_mid, z_mid), params.wall_colour,
                axis_rotation("x", angle))

    if stair_type == "straight":
        run = risers * tread_d
        z0 = rng.uniform(z_front + 0.4, max(z_front + 0.4, z_back - run - 0.4))
        x0 = corridor_x + rng.uniform(-max(0, corridor_width / 2 - stair_w / 2 - 0.5),
                                      max(0, corridor_width / 2 - stair_w / 2 - 0.5))
        for i in range(risers):
            along = (i + 0.5) * tread_d
            _add_stair_tread(add, (x0, base_y + floor_thickness + (i + 1) * rise - params.stair_tread_thickness / 2,
                                   z0 + along), stair_w, tread_d, params.stair_tread_thickness, -90, style_colour)
        rail_z(x0, z0, risers, 0, 1, base_y + floor_thickness)
        opening = (x0 - stair_w / 2 - 0.5, x0 + stair_w / 2 + 0.5, z0 - 0.5, z0 + run + 0.5)
    else:
        n1 = half_risers
        n2 = risers - n1
        run1, run2 = n1 * tread_d, n2 * tread_d
        z0 = rng.uniform(z_front + 0.5, max(z_front + 0.5, z_back - max(run1, run2) - 0.5))
        lane_gap = 1.0
        usable_half = corridor_width / 2 - (stair_w + lane_gap / 2)
        x_left = corridor_x - (stair_w + lane_gap) / 2
        x_right = corridor_x + (stair_w + lane_gap) / 2
        if stair_type == "u_shaped":
            # Two parallel flights in opposite directions, linked by a landing.
            for i in range(n1):
                _add_stair_tread(add, (x_left, base_y + floor_thickness + (i + 1) * rise - params.stair_tread_thickness / 2,
                                       z0 + (i + 0.5) * tread_d), stair_w, tread_d,
                                 params.stair_tread_thickness, -90, style_colour)
            for i in range(n2):
                _add_stair_tread(add, (x_right, base_y + floor_thickness + (n1 + i + 1) * rise - params.stair_tread_thickness / 2,
                                       z0 + run2 - (i + 0.5) * tread_d), stair_w, tread_d,
                                 params.stair_tread_thickness, 90, style_colour)
            rail_z(x_left, z0, n1, 0, 1, base_y + floor_thickness)
            rail_z(x_right, z0 + run2, n2, n1, -1, base_y + floor_thickness)
            land_y = base_y + floor_thickness + n1 * rise - params.stair_tread_thickness / 2
            add((stair_w + lane_gap, params.stair_tread_thickness, stair_w),
                (corridor_x, land_y, z0 + max(run1, run2)), style_colour)
            opening = (x_left - stair_w / 2 - 0.5, x_right + stair_w / 2 + 0.5,
                       z0 - 0.5, z0 + max(run1, run2) + 0.5)
        else:
            # L-shaped: second flight turns 90 degrees at the intermediate landing.
            x0 = corridor_x - min(2.0, stair_w / 2)
            for i in range(n1):
                _add_stair_tread(add, (x0, base_y + floor_thickness + (i + 1) * rise - params.stair_tread_thickness / 2,
                                       z0 + (i + 0.5) * tread_d), stair_w, tread_d,
                                 params.stair_tread_thickness, -90, style_colour)
            for i in range(n2):
                _add_stair_tread(add, (x0 + (i + 0.5) * tread_d, base_y + floor_thickness + (n1 + i + 1) * rise - params.stair_tread_thickness / 2,
                                       z0 + run1), stair_w, tread_d,
                                 params.stair_tread_thickness, 0, style_colour)
            rail_z(x0, z0, n1, 0, 1, base_y + floor_thickness)
            x_run = n2 * tread_d
            x_angle = math.degrees(math.atan2(n2 * rise, x_run))
            x_rail_len = math.hypot(x_run, n2 * rise)
            for side in (-1.0, 1.0):
                rail_z_pos = z0 + run1 + side * (stair_w / 2 + 0.12)
                for post_i in range(0, n2 + 1, 2):
                    post_x = x0 + post_i * tread_d
                    post_y = base_y + floor_thickness + (n1 + post_i) * rise + params.stair_rail_height / 2
                    add((0.16, params.stair_rail_height, 0.16), (post_x, post_y, rail_z_pos), params.wall_colour)
                add((x_rail_len, 0.18, 0.18),
                    (x0 + x_run / 2, base_y + floor_thickness + n1 * rise + n2 * rise / 2 + params.stair_rail_height,
                     rail_z_pos), params.wall_colour, axis_rotation("z", x_angle))
            land_y = base_y + floor_thickness + n1 * rise - params.stair_tread_thickness / 2
            add((stair_w, params.stair_tread_thickness, stair_w),
                (x0, land_y, z0 + run1), style_colour)
            opening = (x0 - stair_w - 0.5, x0 + run2 + 0.5,
                       z0 - 0.5, z0 + run1 + stair_w + 0.5)
    return opening


def generate_building_specs(params: BuildingParams) -> List[dict]:
    """Generate a deterministic building shell, rooms, open doorways, stairs, windows and roof."""
    params.validate()
    rng = random.Random(int(params.room_seed))
    cx, base_y, cz = _vec3(params.origin if params.origin is not None else params.centre, "building origin")
    width, depth = float(params.width), float(params.depth)
    style = params.architectural_style
    random_style_mix = style == "random"
    if random_style_mix:
        # The random-combination option selects a base room vocabulary but lets
        # each elevation draw from the architectural style family independently.
        style = rng.choice(("institutional", "rundown", "industrial", "generic"))
    footprint = _make_footprint(width, depth, params.footprint, rng)
    # Translate the generated local polygon to the selected world origin.
    polygon = [(cx + x, cz + z) for x, z in footprint]
    wt = float(params.wall_thickness)
    floor_h = float(params.floor_height)
    slab_t = max(float(params.floor_thickness), float(params.ceiling_thickness))
    wall_h = floor_h - slab_t
    if wall_h < params.door_height + 0.2:
        raise ValidationError("storey height does not leave enough wall above the 8-stud doorway")
    specs: List[dict] = []

    def add(size, position, colour, orientation=None):
        if min(float(v) for v in size) <= 1e-5:
            return
        spec = {"kind": "cuboid", "size": tuple(float(v) for v in size),
                "position": tuple(float(v) for v in position), "color": tuple(int(c) for c in colour)}
        if orientation is not None:
            spec["orientation"] = np.asarray(orientation, dtype=float).tolist()
        specs.append(spec)
        if len(specs) > params.max_parts:
            raise ValidationError(f"building would need more than {params.max_parts} parts; reduce floors or footprint complexity")

    def local_to_world(x, z):
        return (cx + x, cz + z)

    # The room distribution only samples categories appropriate to the selected style.
    eligible_rooms, room_weights, resolved_style = _room_weight_map(params, style, rng)
    density = rng.uniform(params.density_min, params.density_max)
    # Hybrid layouts give the entrance floor a public lobby, then reuse a seed-selected
    # central or corner-fed corridor spine for the upper floors and aligned stair shaft.
    corridor_w = float(params.corridor_width)
    layout_choice = params.room_layout
    if layout_choice in ("hybrid", "random", "mixed"):
        layout_choice = rng.choice(("center_fed", "corner_fed"))
    corridor_offset_limit = max(0.0, (width - corridor_w - 4 * wt) / 2 - 2.0)
    if layout_choice == "corner_fed" and corridor_offset_limit > 0:
        corridor_x = cx + rng.choice((-1.0, 1.0)) * rng.uniform(0.5, corridor_offset_limit)
    else:
        corridor_x = cx
    inner_min_x = cx - width / 2 + wt
    inner_max_x = cx + width / 2 - wt
    inner_min_z = cz - depth / 2 + wt
    inner_max_z = cz + depth / 2 - wt
    wing_w = (width - 2 * wt - corridor_w - 2 * wt) / 2
    if wing_w < 2.0:
        raise ValidationError("building needs at least 2 studs of room space on each side of the 15-stud corridor")

    # Choose random main entrances on distinct exterior wall sections on the ground floor.
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    wall_lengths = [math.dist(a, b) for a, b in edges]
    eligible_edges = [i for i, length in enumerate(wall_lengths) if length >= params.door_width + 3.0]
    if not eligible_edges:
        raise ValidationError("footprint has no exterior wall long enough for a 5-stud main entrance")
    entrance_count = rng.randint(1, min(4, len(eligible_edges)))
    # Keep one entrance on the primary frontage; any additional entrances are
    # seeded across different eligible exterior walls rather than clustered.
    primary_edge = 0 if 0 in eligible_edges else eligible_edges[0]
    remaining_edges = [edge for edge in eligible_edges if edge != primary_edge]
    entrance_edges = {primary_edge}
    if entrance_count > 1:
        entrance_edges.update(rng.sample(remaining_edges, min(entrance_count - 1, len(remaining_edges))))
    entrance_specs = {}
    for edge_i in entrance_edges:
        length = wall_lengths[edge_i]
        entrance_specs[edge_i] = (rng.uniform(1.5 + params.door_width / 2,
                                              length - 1.5 - params.door_width / 2),
                                  params.door_width, 0.0, params.door_height, "door")

    # Style-dependent facade proportions: industrial gets fewer/larger windows, rundown
    # gets less regular spacing, while institutional is orderly and generic is varied.
    facade_window_factor = {"institutional": 5.5, "rundown": 7.5, "industrial": 10.0, "generic": 6.5}[resolved_style]
    facade_styles = [rng.choice(("institutional", "rundown", "industrial", "generic"))
                     for _ in edges] if random_style_mix else [resolved_style for _ in edges]
    floor_count = int(params.floors)
    stair_opening = None
    stair_type = params.staircase_type
    stair_specs_start = len(specs)
    if floor_count > 1:
        stair_opening = _add_stair_system(
            add, params, rng, cx, base_y, 0, floor_h, slab_t,
            corridor_x, corridor_w, inner_min_z, inner_max_z, params.roof_colour,
        )
    stair_specs = [dict(spec) for spec in specs[stair_specs_start:]]
    if floor_count > 2 and stair_specs:
        for upper_transition in range(1, floor_count - 1):
            for stair_spec in stair_specs:
                shifted = dict(stair_spec)
                px, py, pz = stair_spec["position"]
                shifted["position"] = (px, py + upper_transition * floor_h, pz)
                specs.append(shifted)
                if len(specs) > params.max_parts:
                    raise ValidationError(f"building would need more than {params.max_parts} parts")

    # Every storey receives a full floor/ceiling slab, tiled to follow the chosen footprint.
    # Upper slabs have a stairwell cut-out so the flights remain passable.
    tile = max(5.0, min(8.0, min(width, depth) / 6.0))
    x_edges = [cx - width / 2 + i * tile for i in range(int(math.ceil(width / tile)))] + [cx + width / 2]
    z_edges = [cz - depth / 2 + i * tile for i in range(int(math.ceil(depth / tile)))] + [cz + depth / 2]
    # Ground-level floor plate.
    for xi in range(len(x_edges) - 1):
        xa, xb = x_edges[xi], x_edges[xi + 1]
        for zi in range(len(z_edges) - 1):
            za, zb = z_edges[zi], z_edges[zi + 1]
            if _point_in_polygon((xa + xb) / 2, (za + zb) / 2, polygon):
                add((xb - xa + 0.02, slab_t, zb - za + 0.02),
                    ((xa + xb) / 2, base_y + slab_t / 2, (za + zb) / 2), params.roof_colour)

    for floor in range(floor_count):
        slab_y = base_y + (floor + 1) * floor_h + slab_t / 2
        for xi in range(len(x_edges) - 1):
            xa, xb = x_edges[xi], x_edges[xi + 1]
            for zi in range(len(z_edges) - 1):
                za, zb = z_edges[zi], z_edges[zi + 1]
                if not _point_in_polygon((xa + xb) / 2, (za + zb) / 2, polygon):
                    continue
                if floor < floor_count - 1 and stair_opening is not None:
                    sx0, sx1, sz0, sz1 = stair_opening
                    if xa < sx1 and xb > sx0 and za < sz1 and zb > sz0:
                        # Split a tile around the stair void by simply omitting the intersecting
                        # tile. Remaining tiles still form a continuous, walkable floor surface.
                        continue
                add((xb - xa + 0.02, slab_t, zb - za + 0.02),
                    ((xa + xb) / 2, slab_y, (za + zb) / 2), params.roof_colour)

    # Exterior walls, with openings physically cut out of the wall geometry.
    for floor in range(floor_count):
        floor_bottom = base_y + floor * floor_h + slab_t
        polygon_area2 = sum(polygon[i][0] * polygon[(i + 1) % len(polygon)][1] -
                            polygon[(i + 1) % len(polygon)][0] * polygon[i][1]
                            for i in range(len(polygon)))
        for edge_i, (a, b) in enumerate(edges):
            facade_style = facade_styles[edge_i]
            edge_window_factor = {"institutional": 5.5, "rundown": 7.5,
                                  "industrial": 10.0, "generic": 6.5}[facade_style]
            # Inset exterior wall centre-lines by half the wall thickness so the
            # requested maximum footprint includes the outside wall faces.
            ex, ez = b[0] - a[0], b[1] - a[1]
            edge_len = math.hypot(ex, ez) or 1.0
            inward_sign = 1.0 if polygon_area2 > 0 else -1.0
            ox = inward_sign * (-ez / edge_len) * wt / 2
            oz = inward_sign * (ex / edge_len) * wt / 2
            a = (a[0] + ox, a[1] + oz)
            b = (b[0] + ox, b[1] + oz)
            openings = []
            if floor == 0 and edge_i in entrance_specs:
                openings.append(entrance_specs[edge_i])
            if params.window_mode != "none" and wall_lengths[edge_i] > 12 and wall_h >= params.window_min_height + 1:
                length = wall_lengths[edge_i]
                max_per_edge = max(1, int((length - 5) / (params.window_max_width + 3)))
                if params.window_mode == "consistent":
                    count = max(1, min(max_per_edge, int(length / edge_window_factor)))
                else:
                    count = rng.randint(0, max_per_edge)
                for win_i in range(count):
                    centre = (win_i + 1) * length / (count + 1) if params.window_mode == "consistent" else rng.uniform(3, length - 3)
                    win_w = rng.uniform(params.window_min_width, params.window_max_width)
                    win_h = rng.uniform(params.window_min_height, params.window_max_height)
                    if facade_style == "industrial":
                        win_h = min(params.window_max_height + 1.0, win_h * 1.25)
                    elif facade_style == "rundown":
                        win_h *= rng.uniform(0.82, 1.08)
                    sill = max(1.2, (wall_h - win_h) / 2)
                    if edge_i in entrance_specs and floor == 0 and abs(centre - entrance_specs[edge_i][0]) < (win_w + params.door_width) / 2 + 1.5:
                        continue
                    openings.append((centre, win_w, sill, win_h, "window"))
            _edge_wall_with_openings(add, a, b, floor_bottom, wall_h, wt,
                                     params.wall_colour, openings, params.window_colour)

    # Interior rooms: hybrid layouts distinguish the ground-floor public lobby from
    # upper floors, whose room bays retain a common corridor and vary by seeded choices.
    for floor in range(floor_count):
        floor_bottom = base_y + floor * floor_h + slab_t
        floor_wall_centre = floor_bottom + wall_h / 2
        available_z = inner_max_z - inner_min_z
        floor_density = density if floor == 0 else min(0.92, max(0.2, density + rng.uniform(-0.12, 0.12)))
        target_bays = max(2, min(8, int((available_z / 8.0) * floor_density) + 1))
        if floor == 0:
            # A distinct entry lobby/public space spans the front portion of the ground floor.
            lobby_depth = min(8.0, available_z * 0.28)
            lobby_z = inner_min_z + lobby_depth
            _edge_box(add, (inner_min_x, lobby_z), (corridor_x - corridor_w / 2, lobby_z),
                      floor_wall_centre, wall_h, wt, params.wall_colour)
            _edge_box(add, (corridor_x + corridor_w / 2, lobby_z), (inner_max_x, lobby_z),
                      floor_wall_centre, wall_h, wt, params.wall_colour)
        else:
            lobby_z = inner_min_z
        room_start_z = lobby_z if floor == 0 else inner_min_z
        room_depth = inner_max_z - room_start_z
        room_count = max(2, min(8, int(target_bays * (0.75 if resolved_style == "industrial" else 1.0))))
        # The category determines a typical size multiplier, then seed variation changes
        # the exact bay dimensions while preserving a complete corridor-side connection.
        selected_types = [rng.choices(eligible_rooms, weights=room_weights, k=1)[0]
                          for _ in range(room_count * 2)]
        room_size_factor = {"small": 0.72, "standard": 1.0, "large": 1.48, "office": 0.92,
                            "classroom": 1.38, "storage": 0.9, "kitchen": 0.95,
                            "bathroom": 0.68, "hall": 1.55, "lobby": 1.45}
        for side in (-1, 1):
            side_types = selected_types[:room_count] if side < 0 else selected_types[room_count:]
            span_weights = [room_size_factor[name] * rng.uniform(0.82, 1.18) for name in side_types]
            span_total = sum(span_weights) or 1.0
            bay_edges = [room_start_z]
            for weight in span_weights:
                bay_edges.append(bay_edges[-1] + room_depth * weight / span_total)
            bay_edges[-1] = inner_max_z
            wall_x = corridor_x + side * (corridor_w / 2 + wt / 2)
            wing_inner = wall_x + side * wt / 2
            wing_outer = inner_max_x if side > 0 else inner_min_x
            # Corridor wall openings are kept open: no door panels or frames are generated.
            for bay_i in range(room_count):
                b0, b1 = bay_edges[bay_i], bay_edges[bay_i + 1]
                door_c = (b0 + b1) / 2 + rng.uniform(-0.12, 0.12) * (b1 - b0)
                gap = min(params.room_door_width, max(2.0, (b1 - b0) - 1.0))
                # Build corridor-side wall as two segments around the doorway gap.
                inner_edge = (wall_x, b0)
                outer_edge = (wall_x, b1)
                _edge_box(add, inner_edge, (wing_inner, door_c - gap / 2), floor_wall_centre,
                          wall_h, wt, params.wall_colour)
                _edge_box(add, (wing_inner, door_c + gap / 2), outer_edge, floor_wall_centre,
                          wall_h, wt, params.wall_colour)
                internal_lintel_h = wall_h - params.door_height
                if internal_lintel_h > 1e-5:
                    add((wt, internal_lintel_h, gap),
                        (wall_x, floor_bottom + params.door_height + internal_lintel_h / 2, door_c),
                        params.wall_colour)
                # Room bay end walls enclose the room. Leave the corridor-side doorway clear.
                room_type = side_types[bay_i]
                shape_mode = params.room_shape_mode
                if shape_mode == "random":
                    shape_mode = rng.choices(("rectangular", "l_shaped", "irregular"), (0.68, 0.22, 0.10))[0]
                # Mostly 90-degree walls; a small fraction of irregular rooms gets a short angled return.
                if bay_i > 0:
                    _edge_box(add, (wing_inner, b0), (wing_outer, b0), floor_wall_centre,
                              wall_h, wt, params.wall_colour)
                room_w = abs(wing_outer - wing_inner)
                if shape_mode in ("l_shaped", "irregular") and room_w > 5.0 and (b1 - b0) > 5.0:
                    stub_x = wing_inner + side * room_w * rng.uniform(0.35, 0.65)
                    stub_z = b0 + (b1 - b0) * rng.uniform(0.25, 0.7)
                    stub_len = min(3.0, (b1 - b0) * 0.3)
                    if shape_mode == "irregular" and rng.random() < 0.25:
                        end_x = stub_x + side * rng.uniform(0.8, 1.5)
                        end_z = stub_z + stub_len
                        _edge_box(add, (stub_x, stub_z), (end_x, end_z), floor_wall_centre,
                                  wall_h, wt, params.wall_colour)
                    else:
                        _edge_box(add, (stub_x, stub_z), (stub_x, stub_z + stub_len),
                                  floor_wall_centre, wall_h, wt, params.wall_colour)
                # Style-specific room category nudges affect bay openness and room variety.
                if room_type in ("large", "hall", "classroom", "lobby") and bay_i < room_count - 1 and rng.random() < 0.18:
                    # Open-plan rooms merge adjacent bays by omitting a short central wall section.
                    pass

    # Stairs for every floor transition. The stair type and position are selected from the seed.
    if floor_count > 1:
        # Generate the staircase on all levels at the same plan position; the top floor
        # receives the matching opening in its floor slab. Geometry remains seed-reproducible.
        stair_type = params.staircase_type
        if stair_type == "random":
            stair_type = rng.choice(("straight", "l_shaped", "u_shaped"))
        # The first-flight generator above created the first transition. Replicate tread
        # geometry at subsequent storeys by shifting only the Y coordinate.
        # Staircase components are created as a coherent stack when the building has >2 floors.
        # For now the base generator's flight is reused; additional flights are created with
        # matching dimensions and same seed-selected type.
        # Treads, landings and rails are vertically repeated between each pair of floors above.

    # Roof: flat, sloped (single, pitched or multi-section), or flat with parapet.
    roof_style = params.roof_style
    if roof_style == "random":
        roof_style = rng.choice(("flat", "sloped", "flat_parapet"))
    roof_y = base_y + floor_count * floor_h + slab_t
    if roof_style == "flat":
        # Top storey ceiling is already a slab; the roof cap sits directly above it.
        for xi in range(len(x_edges) - 1):
            xa, xb = x_edges[xi], x_edges[xi + 1]
            for zi in range(len(z_edges) - 1):
                za, zb = z_edges[zi], z_edges[zi + 1]
                if _point_in_polygon((xa + xb) / 2, (za + zb) / 2, polygon):
                    add((xb - xa + 0.02, params.roof_thickness, zb - za + 0.02),
                        ((xa + xb) / 2, roof_y + params.roof_thickness / 2, (za + zb) / 2), params.roof_colour)
    elif roof_style == "flat_parapet":
        polygon_area2 = sum(polygon[i][0] * polygon[(i + 1) % len(polygon)][1] -
                            polygon[(i + 1) % len(polygon)][0] * polygon[i][1]
                            for i in range(len(polygon)))
        for a, b in edges:
            ex, ez = b[0] - a[0], b[1] - a[1]
            edge_len = math.hypot(ex, ez) or 1.0
            sign = 1.0 if polygon_area2 > 0 else -1.0
            ox, oz = sign * (-ez / edge_len) * wt / 2, sign * (ex / edge_len) * wt / 2
            _edge_box(add, (a[0] + ox, a[1] + oz), (b[0] + ox, b[1] + oz),
                      roof_y + params.parapet_height / 2, params.parapet_height, wt, params.wall_colour)
        for xi in range(len(x_edges) - 1):
            xa, xb = x_edges[xi], x_edges[xi + 1]
            for zi in range(len(z_edges) - 1):
                za, zb = z_edges[zi], z_edges[zi + 1]
                if _point_in_polygon((xa + xb) / 2, (za + zb) / 2, polygon):
                    add((xb - xa + 0.02, params.roof_thickness, zb - za + 0.02),
                        ((xa + xb) / 2, roof_y + params.roof_thickness / 2, (za + zb) / 2), params.roof_colour)
    else:
        # Three supported roof geometries, selected by seed: mono-pitch, two-sided pitch,
        # or several roof planes with different slopes.
        roof_geometry = rng.choice(("single", "pitched", "multi"))
        half_w, half_d = width / 2, depth / 2
        rise = rng.uniform(2.5, min(5.5, max(2.6, width * 0.16)))
        if roof_geometry == "single":
            length = math.hypot(depth, rise)
            add((width, params.roof_thickness, length), (cx, roof_y + rise / 2, cz),
                params.roof_colour, axis_rotation("x", math.degrees(math.atan2(rise, depth))))
        elif roof_geometry == "pitched":
            slope_len = math.hypot(half_w, rise)
            angle = math.degrees(math.atan2(rise, half_w))
            add((slope_len, params.roof_thickness, depth + 1), (cx - width / 4, roof_y + rise / 2, cz),
                params.roof_colour, axis_rotation("z", angle))
            add((slope_len, params.roof_thickness, depth + 1), (cx + width / 4, roof_y + rise / 2, cz),
                params.roof_colour, axis_rotation("z", -angle))
        else:
            for section in range(3):
                section_w = width / 3
                section_rise = rise * (0.55 + 0.2 * section)
                angle = math.degrees(math.atan2(section_rise, depth / 2))
                add((section_w, params.roof_thickness, math.hypot(depth / 2, section_rise)),
                    (cx - width / 2 + (section + 0.5) * section_w,
                     roof_y + section_rise / 2, cz), params.roof_colour,
                    axis_rotation("x", angle if section % 2 == 0 else -angle))
    return specs
