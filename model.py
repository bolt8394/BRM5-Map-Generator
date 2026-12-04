"""Canonical model data and the single transformation pipeline.

The Model stores ORIGINAL values only.  ``resolve_model`` derives scaled/translated
values from them every time, so nothing accumulates rounding error.  The preview,
the dimension calculator and the command generator all call ``resolve_model``.

Pipeline for each shape:
    size_final     = k * size
    position_final = start + k * (position - anchor)
    rotation       = unchanged (matrix built from the Euler triple)
where ``anchor`` is the minimum corner of the union of all shapes' UNROTATED
bounding boxes and k is the global scale factor.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from config import CUBOID, SHAPE_KINDS, WEDGE, AppConfig
from geometry import Mesh, unrotated_bounds, world_mesh
from rotation import euler_to_matrix, export_euler, matrix_to_euler, validate_orientation
from validation import (
    ValidationError,
    parse_vec3,
    validate_color,
    validate_scale,
    validate_size,
    validate_world_id,
)

_ids = itertools.count(1)


@dataclass
class Shape:
    kind: str
    size: tuple = (4.0, 4.0, 4.0)
    position: tuple = (0.0, 0.0, 0.0)  # bounding-box centre
    rotation: tuple = (0.0, 0.0, 0.0)  # degrees, as typed by the user
    color: tuple = (163, 162, 165)
    uid: int = field(default_factory=lambda: next(_ids))
    # Exact orientation (3x3 rotation matrix, columns = local axes in world space).  When set it is
    # AUTHORITATIVE and ``rotation`` is ignored: the Euler triple is derived from it at export time with
    # the configured console convention, so changing that convention never changes the pose.
    orientation: Optional[np.ndarray] = field(default=None, compare=False)

    def __post_init__(self):
        if self.kind not in SHAPE_KINDS:
            raise ValidationError(f"unknown shape kind: {self.kind}")
        self.size = validate_size(self.size)
        self.position = parse_vec3(self.position, "position")
        self.rotation = parse_vec3(self.rotation, "rotation")
        self.color = validate_color(self.color)
        if self.orientation is not None:
            self.orientation = validate_orientation(self.orientation)

    @property
    def label(self) -> str:
        return f"{self.kind.capitalize()} #{self.uid}"


@dataclass(frozen=True)
class ResolvedShape:
    uid: int
    kind: str
    size: tuple  # final (scaled)
    position: tuple  # final (translated + scaled), bounding-box centre
    rotation: tuple  # Euler triple to export
    matrix: np.ndarray
    color: tuple
    mesh: Mesh  # world-space


class Model:
    """Single source of truth for the editable model."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self.config.validate()
        self.shapes: List[Shape] = []
        self._world_id = "1"
        self._start = (0.0, 0.0, 0.0)
        self._scale = 1.0
        self._listeners = []

    # -- change notification -------------------------------------------------
    def subscribe(self, callback) -> None:
        self._listeners.append(callback)

    def _changed(self) -> None:
        for cb in list(self._listeners):
            cb()

    # -- global settings -----------------------------------------------------
    @property
    def world_id(self) -> str:
        return self._world_id

    @world_id.setter
    def world_id(self, value) -> None:
        self._world_id = validate_world_id(value, self.config.console.world_id_pattern)
        self._changed()

    @property
    def start(self) -> tuple:
        return self._start

    @start.setter
    def start(self, value) -> None:
        self._start = parse_vec3(value, "start")
        self._changed()

    @property
    def scale(self) -> float:
        return self._scale

    @scale.setter
    def scale(self, value) -> None:
        self._scale = validate_scale(value, "scale")
        self._changed()

    # -- shape management ----------------------------------------------------
    def add(self, kind: str, **kwargs) -> Shape:
        shape = Shape(kind, **kwargs)
        self.shapes.append(shape)
        self._changed()
        return shape

    def add_many(self, kind: Optional[str], specs, replace: bool = False) -> List[Shape]:
        """Add many shapes with ONE change notification (specs: dicts of Shape kwargs).

        ``kind`` applies to every spec; pass None when each spec carries its own "kind".
        Everything is validated before anything is added, so a bad spec changes nothing.
        """
        new = []
        for spec in specs:
            spec = dict(spec)
            k = spec.pop("kind", None) or kind
            if k is None:
                raise ValidationError("a shape kind is required")
            new.append(Shape(k, **spec))
        if replace:
            self.shapes = []
        self.shapes.extend(new)
        self._changed()
        return new

    def get(self, uid: int) -> Shape:
        for s in self.shapes:
            if s.uid == uid:
                return s
        raise KeyError(uid)

    def remove(self, uid: int) -> None:
        self.shapes.remove(self.get(uid))
        self._changed()

    def duplicate(self, uid: int, offset=(1.0, 0.0, 0.0)) -> Shape:
        src = self.get(uid)
        off = parse_vec3(offset, "offset")
        new = Shape(
            src.kind,
            size=src.size,
            position=tuple(p + o for p, o in zip(src.position, off)),
            rotation=src.rotation,
            color=src.color,
            orientation=None if src.orientation is None else src.orientation.copy(),
        )
        self.shapes.insert(self.shapes.index(src) + 1, new)
        self._changed()
        return new

    def update(self, uid: int, *, size=None, position=None, rotation=None, color=None) -> Shape:
        """Validate everything first, then apply, so a bad value changes nothing."""
        shape = self.get(uid)
        new_size = validate_size(size) if size is not None else shape.size
        new_pos = parse_vec3(position, "position") if position is not None else shape.position
        new_col = validate_color(color) if color is not None else shape.color
        new_rot, new_orientation = shape.rotation, shape.orientation
        if rotation is not None:
            typed = parse_vec3(rotation, "rotation")
            if shape.orientation is None:
                new_rot = typed
            elif any(abs(a - b) > 1e-4 for a, b in zip(typed, self.effective_rotation(shape))):
                # the user typed different angles: they replace the exact imported orientation
                new_rot, new_orientation = typed, None
        shape.size, shape.position, shape.rotation, shape.color = new_size, new_pos, new_rot, new_col
        shape.orientation = new_orientation
        self._changed()
        return shape

    def effective_rotation(self, shape: Shape) -> tuple:
        """Euler triple (degrees) shown for / exported with ``shape`` under the current convention."""
        if shape.orientation is None:
            return shape.rotation
        return matrix_to_euler(shape.orientation, self.config.rotation)

    def clear(self) -> None:
        self.shapes.clear()
        self._changed()

    # -- counts --------------------------------------------------------------
    def count(self, kind: Optional[str] = None) -> int:
        if kind is None:
            return len(self.shapes)
        return sum(1 for s in self.shapes if s.kind == kind)

    # -- anchor --------------------------------------------------------------
    def anchor(self) -> np.ndarray:
        """Minimum corner of the union of unrotated bounding boxes (original data)."""
        if not self.shapes:
            return np.zeros(3)
        mins = [unrotated_bounds(s.position, s.size)[0] for s in self.shapes]
        return np.min(mins, axis=0)

    def local_extent(self) -> np.ndarray:
        """Size of the unrotated local bounding box at scale 1."""
        if not self.shapes:
            return np.zeros(3)
        lo = self.anchor()
        hi = np.max([unrotated_bounds(s.position, s.size)[1] for s in self.shapes], axis=0)
        return hi - lo

    def set_start_from_current_anchor(self) -> None:
        self.start = tuple(float(v) for v in self.anchor())

    # -- (de)serialisation ---------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "world_id": self.world_id,
            "start": list(self.start),
            "scale": self.scale,
            "shapes": [
                {
                    "kind": s.kind,
                    "size": list(s.size),
                    "position": list(s.position),
                    "rotation": list(self.effective_rotation(s)),
                    "color": list(s.color),
                    **({"orientation": s.orientation.tolist()} if s.orientation is not None else {}),
                }
                for s in self.shapes
            ],
        }

    def load_dict(self, data: dict) -> None:
        shapes = [
            Shape(
                d["kind"],
                size=tuple(d["size"]),
                position=tuple(d["position"]),
                rotation=tuple(d.get("rotation", (0, 0, 0))),
                color=tuple(d.get("color", (163, 162, 165))),
                orientation=d.get("orientation"),
            )
            for d in data.get("shapes", [])
        ]
        world_id = validate_world_id(data.get("world_id", "1"), self.config.console.world_id_pattern)
        start = parse_vec3(data.get("start", (0, 0, 0)), "start")
        scale = validate_scale(data.get("scale", 1.0))
        self.shapes, self._world_id, self._start, self._scale = shapes, world_id, start, scale
        self._changed()


def resolve_model(model: Model, scale: Optional[float] = None, start=None) -> List[ResolvedShape]:
    """The one transformation pipeline: original data -> final world-space shapes."""
    k = model.scale if scale is None else validate_scale(scale)
    origin = np.asarray(model.start if start is None else start, dtype=float)
    anchor = model.anchor()
    cfg = model.config
    out = []
    for s in model.shapes:
        size = tuple(float(k * v) for v in s.size)
        pos = origin + k * (np.asarray(s.position, dtype=float) - anchor)
        if s.orientation is not None:
            matrix = s.orientation
            export_rot = matrix_to_euler(matrix, cfg.rotation)  # convert only here, at export
        else:
            matrix = euler_to_matrix(*s.rotation, cfg.rotation)
            export_rot = export_euler(*s.rotation, cfg.rotation)
        mesh = world_mesh(s.kind, size, pos, matrix, cfg.wedge.high_side, cfg.cylinder.axis)
        out.append(
            ResolvedShape(
                uid=s.uid,
                kind=s.kind,
                size=size,
                position=tuple(float(v) for v in pos),
                rotation=export_rot,
                matrix=matrix,
                color=s.color,
                mesh=mesh,
            )
        )
    return out
