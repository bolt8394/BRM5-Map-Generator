"""Overall model dimensions computed from the TRANSFORMED geometry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import CUBOID, CYLINDER, WEDGE
from model import Model, resolve_model
from validation import ValidationError, parse_float, validate_scale

AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class ModelDimensions:
    minimum: tuple
    maximum: tuple
    size: tuple  # width (X), height (Y), depth (Z)
    start: tuple
    anchor: tuple  # original-data anchor (min corner of unrotated local box)
    local_extent: tuple  # unrotated bounding box size at scale 1
    scale: float
    cuboids: int
    wedges: int
    total: int
    cylinders: int = 0


def compute_bounds(resolved):
    """(min, max) over the vertices of every resolved shape, or None if empty."""
    if not resolved:
        return None
    verts = np.vstack([r.mesh.vertices for r in resolved])
    return verts.min(axis=0), verts.max(axis=0)


def compute_dimensions(model: Model) -> ModelDimensions:
    resolved = resolve_model(model)
    b = compute_bounds(resolved)
    lo, hi = (np.zeros(3), np.zeros(3)) if b is None else b
    return ModelDimensions(
        minimum=tuple(float(v) for v in lo),
        maximum=tuple(float(v) for v in hi),
        size=tuple(float(v) for v in (hi - lo)),
        start=tuple(model.start),
        anchor=tuple(float(v) for v in model.anchor()),
        local_extent=tuple(float(v) for v in model.local_extent()),
        scale=model.scale,
        cuboids=model.count(CUBOID),
        wedges=model.count(WEDGE),
        total=model.count(),
        cylinders=model.count(CYLINDER),
    )


def scale_for_target(model: Model, axis: str, target) -> float:
    """Scale factor that makes the overall transformed size along ``axis`` equal ``target``.

    Overall size is exactly proportional to the scale factor (rotation does not change
    with scale), so it is measured once at scale 1 and divided.
    """
    axis = axis.lower()
    if axis not in AXES:
        raise ValidationError("axis must be x, y or z")
    target = validate_scale(parse_float(target, "target"), "target dimension")
    b = compute_bounds(resolve_model(model, scale=1.0))
    if b is None:
        raise ValidationError("the model is empty")
    current = float(b[1][AXES[axis]] - b[0][AXES[axis]])
    if current <= 1e-12:
        raise ValidationError(f"the model has no extent along {axis.upper()}")
    return target / current
